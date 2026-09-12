#include "ppm.h"

#include <stdio.h>
#include <string.h>

/* The Netpbm header is: magic, then three unsigned decimal values separated by
 * whitespace, then EXACTLY ONE whitespace byte, then the raster. Comments run
 * from '#' to end of line and may appear anywhere whitespace may.
 *
 * The single-whitespace rule matters: the raster's first byte can itself be a
 * space, a newline, or anything else, so skipping "all whitespace" after
 * maxval would eat pixels of a dark image and shift every row after it. That
 * is the classic bug in hand-rolled PPM readers, and it produces an image that
 * still looks almost right. */

static bool is_ws(uint8_t c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

/* Advance past whitespace and comments. False at end of input. */
static bool skip_blanks(const uint8_t *b, size_t n, size_t *i)
{
    for (;;) {
        while (*i < n && is_ws(b[*i])) (*i)++;
        if (*i < n && b[*i] == '#') {
            while (*i < n && b[*i] != '\n') (*i)++;
            continue;
        }
        return *i < n;
    }
}

/* One unsigned decimal value. Bounded as it is parsed rather than after, so a
 * pathological run of digits cannot overflow on the way to being rejected. */
static bool read_uint(const uint8_t *b, size_t n, size_t *i, long *out)
{
    if (!skip_blanks(b, n, i)) return false;
    if (b[*i] < '0' || b[*i] > '9') return false;

    long v = 0;
    while (*i < n && b[*i] >= '0' && b[*i] <= '9') {
        int d = b[*i] - '0';
        if (v > (TC_PPM_MAX_DIM * 10L)) return false;   /* far past anything valid */
        v = v * 10 + d;
        (*i)++;
    }
    *out = v;
    return true;
}

bool tc_ppm_decode(const uint8_t *bytes, size_t n, arena_t *a,
                   uint8_t **rgb, int *w, int *h, char err[128])
{
    *rgb = NULL; *w = 0; *h = 0;

    if (n < 2 || bytes[0] != 'P') {
        snprintf(err, 128, "not a Netpbm file: no P magic");
        return false;
    }
    if (bytes[1] == '1' || bytes[1] == '2' || bytes[1] == '3') {
        snprintf(err, 128, "P%c is the ASCII variant; this reader takes binary "
                           "P6 or P5 only", bytes[1]);
        return false;
    }
    if (bytes[1] != '6' && bytes[1] != '5') {
        snprintf(err, 128, "magic is P%c, not P6 or P5", bytes[1]);
        return false;
    }
    bool gray = bytes[1] == '5';

    size_t i = 2;
    long lw = 0, lh = 0, lmax = 0;
    if (!read_uint(bytes, n, &i, &lw) ||
        !read_uint(bytes, n, &i, &lh) ||
        !read_uint(bytes, n, &i, &lmax)) {
        snprintf(err, 128, "header is truncated or non-numeric");
        return false;
    }

    /* Exactly one whitespace byte, then the raster. */
    if (i >= n || !is_ws(bytes[i])) {
        snprintf(err, 128, "no whitespace between maxval and the raster");
        return false;
    }
    i++;

    if (lw < 1 || lh < 1 || lw > TC_PPM_MAX_DIM || lh > TC_PPM_MAX_DIM) {
        snprintf(err, 128, "dimensions %ldx%ld outside 1..%d", lw, lh, TC_PPM_MAX_DIM);
        return false;
    }
    if (lmax != 255) {
        /* 16-bit samples and scaled maxvals are both real Netpbm, and both
         * would be a guess here: one needs byte-swapping, the other needs a
         * rescale whose rounding has to match PIL's to be worth anything.
         * Refusing names the fix instead of inventing pixels. */
        snprintf(err, 128, "maxval is %ld; this reader takes 8-bit files only "
                           "(maxval 255)", lmax);
        return false;
    }

    size_t iw = (size_t)lw, ih = (size_t)lh;
    size_t need = iw * ih * (gray ? 1u : 3u);
    size_t have = n - i;
    if (have < need) {
        snprintf(err, 128, "raster is truncated: %zu bytes for a %ldx%ld P%c, "
                           "expected %zu", have, lw, lh, gray ? '5' : '6', need);
        return false;
    }

    uint8_t *out = arena_alloc(a, iw * ih * 3, 1);
    if (out == NULL) {
        snprintf(err, 128, "arena cannot supply %zu bytes for %ldx%ld RGB",
                 iw * ih * 3, lw, lh);
        return false;
    }

    const uint8_t *src = bytes + i;
    if (gray) {
        for (size_t p = 0; p < iw * ih; p++) {
            uint8_t v = src[p];
            out[p * 3 + 0] = v;
            out[p * 3 + 1] = v;
            out[p * 3 + 2] = v;
        }
    } else {
        memcpy(out, src, need);
    }

    *rgb = out;
    *w = (int)lw;
    *h = (int)lh;
    err[0] = '\0';
    return true;
}

bool tc_ppm_load(const char *path, arena_t *a,
                 uint8_t **rgb, int *w, int *h, char err[128])
{
    *rgb = NULL; *w = 0; *h = 0;

    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        snprintf(err, 128, "cannot open %s", path);
        return false;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        snprintf(err, 128, "%s is not seekable", path);
        fclose(f);
        return false;
    }
    long sz = ftell(f);
    if (sz < 0) {
        snprintf(err, 128, "cannot size %s", path);
        fclose(f);
        return false;
    }
    rewind(f);

    /* The file lands in the arena too, so a caller can mark/release around the
     * whole call and get every byte back. */
    uint8_t *buf = arena_alloc(a, (size_t)sz + 1, 1);
    if (buf == NULL) {
        snprintf(err, 128, "arena cannot supply %ld bytes for %s", sz, path);
        fclose(f);
        return false;
    }
    size_t got = fread(buf, 1, (size_t)sz, f);
    int ferr = ferror(f);
    fclose(f);
    if (ferr != 0 || got != (size_t)sz) {
        snprintf(err, 128, "short read on %s: %zu of %ld bytes", path, got, sz);
        return false;
    }

    return tc_ppm_decode(buf, got, a, rgb, w, h, err);
}
