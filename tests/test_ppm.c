/* Gate for the Netpbm reader.
 *
 * Two halves. The unit half feeds hand-built headers straight from memory,
 * because the interesting cases are all malformed and no file should have to
 * exist for them. The second half decodes tests/fixtures/photo.ppm and requires
 * it to equal `in.photo` from tests/fixtures/image.gguf byte for byte — the
 * same pixels written twice by the same generator, so the decoder is checked
 * against the preprocessing fixture rather than against itself.
 *
 * The case worth understanding is `raster_starts_with_space`. The Netpbm
 * header ends with EXACTLY ONE whitespace byte before the raster, so a reader
 * that skips "all whitespace" eats the first pixel of any image whose first
 * byte happens to be 0x20, 0x0a or 0x09 — and then every row after it is
 * shifted by one. The image still looks almost right, which is what makes it
 * worth a test rather than a comment.
 */
#include "tt.h"
#include "arena.h"
#include "gguf.h"
#include "ppm.h"

#include <stdint.h>
#include <stdlib.h>

#define FIXTURE_ENV  "ROOFLINE_IMAGE_FIXTURES"
#define FIXTURE_PATH "tests/fixtures/image.gguf"
#define PPM_ENV      "ROOFLINE_PHOTO_PPM"
#define PPM_PATH     "tests/fixtures/photo.ppm"

/* Decode that must succeed, with the shape it must have. */
static const uint8_t *ok(arena_t *a, const char *what,
                         const void *bytes, size_t n, int ew, int eh)
{
    uint8_t *rgb = NULL;
    int w = -1, h = -1;
    char err[128] = "unset";
    bool r = tc_ppm_decode((const uint8_t *)bytes, n, a, &rgb, &w, &h, err);
    tt_ran++;
    if (!r) {
        tt_fail++;
        fprintf(stderr, "  \033[31mFAIL\033[0m %s: refused with \"%s\"\n", what, err);
        return NULL;
    }
    CHECK_EQ_U(w, ew);
    CHECK_EQ_U(h, eh);
    CHECK_STR(err, "");
    return rgb;
}

/* Decode that must be refused, and must say why. */
static void refused(arena_t *a, const char *what, const void *bytes, size_t n)
{
    uint8_t *rgb = (uint8_t *)1;
    int w = -1, h = -1;
    char err[128] = "";
    bool r = tc_ppm_decode((const uint8_t *)bytes, n, a, &rgb, &w, &h, err);
    tt_ran++;
    if (r) {
        tt_fail++;
        fprintf(stderr, "  \033[31mFAIL\033[0m %s: accepted, %dx%d\n", what, w, h);
        return;
    }
    /* A refusal with no reason is only half a refusal. */
    CHECK(err[0] != '\0');
    CHECK(rgb == NULL);
}

int main(void)
{
    arena_t a = arena_create(8ull << 20, "ppm");
    CHECK(arena_ok(&a));

    /* --- the happy paths --------------------------------------------- */

    /* P6, 2x1: two pixels, six bytes. */
    const uint8_t p6[] = "P6\n2 1\n255\n" "\x01\x02\x03" "\xfe\xfd\xfc";
    const uint8_t *d = ok(&a, "p6 minimal", p6, sizeof p6 - 1, 2, 1);
    if (d != NULL) {
        CHECK_EQ_U(d[0], 1);   CHECK_EQ_U(d[1], 2);   CHECK_EQ_U(d[2], 3);
        CHECK_EQ_U(d[3], 254); CHECK_EQ_U(d[4], 253); CHECK_EQ_U(d[5], 252);
    }

    /* P5 grayscale expands by replication, as PIL's convert("RGB") does. */
    const uint8_t p5[] = "P5\n2 1\n255\n" "\x10\x20";
    d = ok(&a, "p5 grayscale", p5, sizeof p5 - 1, 2, 1);
    if (d != NULL) {
        CHECK_EQ_U(d[0], 0x10); CHECK_EQ_U(d[1], 0x10); CHECK_EQ_U(d[2], 0x10);
        CHECK_EQ_U(d[3], 0x20); CHECK_EQ_U(d[4], 0x20); CHECK_EQ_U(d[5], 0x20);
    }

    /* Comments and runs of whitespace are legal anywhere in the header. */
    const uint8_t cmt[] = "P6 # written by something\n\n  2\t1\n# another\n255\n"
                          "\x01\x02\x03" "\x04\x05\x06";
    d = ok(&a, "header comments", cmt, sizeof cmt - 1, 2, 1);
    if (d != NULL) { CHECK_EQ_U(d[0], 1); CHECK_EQ_U(d[5], 6); }

    /* THE one: the raster's first byte is itself whitespace. A reader that
     * skips whitespace after maxval loses it and shifts the whole image. */
    const uint8_t sp[] = "P6\n1 2\n255\n" "\x20\x20\x20" "\x0a\x09\x0d";
    d = ok(&a, "raster_starts_with_space", sp, sizeof sp - 1, 1, 2);
    if (d != NULL) {
        CHECK_EQ_U(d[0], 0x20); CHECK_EQ_U(d[1], 0x20); CHECK_EQ_U(d[2], 0x20);
        CHECK_EQ_U(d[3], 0x0a); CHECK_EQ_U(d[4], 0x09); CHECK_EQ_U(d[5], 0x0d);
    }

    /* Trailing bytes after a complete raster are ignored, not an error. */
    const uint8_t tail[] = "P6\n1 1\n255\n" "\x07\x08\x09" "\n\n";
    d = ok(&a, "trailing newline", tail, sizeof tail - 1, 1, 1);
    if (d != NULL) { CHECK_EQ_U(d[0], 7); CHECK_EQ_U(d[2], 9); }

    /* --- the refusals ------------------------------------------------- */

    refused(&a, "empty",            "",                          0);
    refused(&a, "magic only",       "P",                         1);
    refused(&a, "not netpbm",       "\x89PNG\r\n\x1a\n",         8);
    refused(&a, "P4 bitmap",        "P4\n8 1\n\xff",             9);
    refused(&a, "P3 ascii",         "P3\n1 1\n255\n0 0 0\n",     19);
    refused(&a, "header truncated", "P6\n2 2\n",                 7);
    refused(&a, "non-numeric dim",  "P6\nx 2\n255\n123",         15);
    refused(&a, "no ws before raster", "P6\n1 1\n255#\x01\x02\x03", 15);
    refused(&a, "zero width",       "P6\n0 1\n255\n\x01\x02\x03", 15);
    refused(&a, "dim too large",    "P6\n70000 1\n255\nxxx",     19);
    refused(&a, "maxval 65535",     "P6\n1 1\n65535\n\x01\x02\x03\x04\x05\x06", 20);
    refused(&a, "maxval 1",         "P6\n1 1\n1\n\x01\x02\x03",  13);
    /* One byte short of a 2x2 RGB raster. */
    refused(&a, "raster truncated",
            "P6\n2 2\n255\n" "\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b", 22);

    /* Exhaustion is a refusal with a reason, not a crash.
     *
     * The image has to be big enough that one PAGE cannot hold it: an arena
     * asks mmap for whole pages, so a 64-byte reservation still hands out
     * 16 KiB here and a small image would quietly succeed. 512x512x3 is
     * 768 KiB, past any page size this runs on. */
    {
        arena_t tiny = arena_create(64, "tiny");
        CHECK(arena_ok(&tiny));
        uint8_t *rgb = (uint8_t *)1;
        int w = 0, h = 0;
        char err[128] = "";
        const uint8_t big[] = "P6\n512 512\n255\n";
        size_t hdr = sizeof big - 1, need = (size_t)512 * 512 * 3;
        uint8_t *buf = (uint8_t *)calloc(hdr + need, 1);
        CHECK(buf != NULL);
        if (buf != NULL) {
            memcpy(buf, big, hdr);
            CHECK(tc_ppm_decode(buf, hdr + need, &tiny, &rgb, &w, &h, err) == false);
            CHECK(err[0] != '\0');
            free(buf);
        }
        arena_destroy(&tiny);
    }

    /* A path that does not exist is a message, not a crash. */
    {
        uint8_t *rgb = (uint8_t *)1;
        int w = 0, h = 0;
        char err[128] = "";
        CHECK(tc_ppm_load("tests/fixtures/definitely-not-here.ppm",
                          &a, &rgb, &w, &h, err) == false);
        CHECK(err[0] != '\0');
    }

    /* --- against the preprocessing fixture ----------------------------- */

    const char *fxpath = getenv(FIXTURE_ENV);
    const char *ppmpath = getenv(PPM_ENV);
    if (fxpath == NULL)  fxpath  = FIXTURE_PATH;
    if (ppmpath == NULL) ppmpath = PPM_PATH;

    arena_t fxarena = arena_create(8ull << 20, "fixtures");
    gguf_t fx;
    if (!gguf_open(&fx, fxpath, &fxarena)) {
        fprintf(stderr, "  \033[31mFAIL\033[0m fixtures %s: %s\n", fxpath, fx.err);
        return 1;
    }
    const gguf_tensor_t *t = gguf_tensor(&fx, "in.photo");
    if (t == NULL || t->type != GGML_TYPE_I8) {
        fprintf(stderr, "  fixture lacks in.photo\n");
        return 1;
    }

    uint8_t *rgb = NULL;
    int w = 0, h = 0;
    char err[128] = "unset";
    tt_ran++;
    if (!tc_ppm_load(ppmpath, &a, &rgb, &w, &h, err)) {
        tt_fail++;
        fprintf(stderr, "  \033[31mFAIL\033[0m %s: %s\n", ppmpath, err);
    } else {
        CHECK_EQ_U(w, 320);
        CHECK_EQ_U(h, 240);
        CHECK_EQ_U((uint64_t)w * (uint64_t)h * 3, t->n_elem);
        const uint8_t *want = (const uint8_t *)t->data;
        size_t n = (size_t)w * (size_t)h * 3, bad = 0, first = 0;
        for (size_t i = 0; i < n; i++)
            if (rgb[i] != want[i]) { if (bad == 0) first = i; bad++; }
        tt_ran++;
        if (bad != 0) {
            tt_fail++;
            fprintf(stderr, "  \033[31mFAIL\033[0m photo.ppm vs in.photo: %zu of "
                            "%zu bytes differ, first at %zu (%u vs %u)\n",
                    bad, n, first, (unsigned)rgb[first], (unsigned)want[first]);
        } else {
            printf("   %s: %dx%d, identical to in.photo (%zu bytes)\n",
                   ppmpath, w, h, n);
        }
    }

    gguf_close(&fx);
    arena_destroy(&fxarena);
    arena_destroy(&a);
    TT_DONE();
}
