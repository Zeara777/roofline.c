#include "image.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/* ---------------------------------------------------------------------------
 * Pillow's resampler, ported from src/libImaging/Resample.c (Pillow 12.3.0,
 * the version pinned in requirements.txt). The arithmetic is copied
 * deliberately, down to the rounding, because the gate is bit equality with
 * PIL's output rather than a tolerance — see image.h.
 *
 * What matters, and would be easy to "improve" into a mismatch:
 *   - the filter is bicubic with a = -0.5, and its support (2.0) is *scaled by
 *     the downsampling factor*, so downscaling averages over a wide window and
 *     antialiases. Upscaling uses filterscale 1.0;
 *   - coefficients are normalized to sum 1 in double, then converted to 22-bit
 *     fixed point by truncation of (+/-0.5 + k * 2^22);
 *   - each accumulator starts at 2^21, so the final arithmetic shift rounds
 *     half up, and the result is clipped to a byte after EVERY pass;
 *   - a pass whose dimension does not change is skipped entirely, so those
 *     pixels are passed through untouched rather than round-tripped.
 * ------------------------------------------------------------------------- */

#define PRECISION_BITS  (32 - 8 - 2)   /* 22 */
#define BICUBIC_SUPPORT 2.0
#define MAX_DIM         65535          /* refuse absurd inputs rather than overflow */

static double bicubic_filter(double x)
{
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

/* Pillow clips with a lookup table over an arithmetic shift; this is the same
 * function written out. The accumulator is int64 here where Pillow uses int:
 * in range the result is identical, and out of range Pillow would be undefined
 * rather than merely clipped. */
static uint8_t clip8(int64_t v)
{
    int64_t s = v >> PRECISION_BITS;
    if (s < 0)   return 0;
    if (s > 255) return 255;
    return (uint8_t)s;
}

/* Coefficients for one axis, in the fixed-point form the passes consume.
 * Returns ksize, or 0 if the arena cannot supply the memory. */
static int precompute_coeffs(int in_size, int out_size, arena_t *a,
                             int **boundsp, int32_t **kkp)
{
    double scale       = (double)in_size / (double)out_size;
    double filterscale = scale < 1.0 ? 1.0 : scale;
    double support     = BICUBIC_SUPPORT * filterscale;
    int    ksize       = (int)ceil(support) * 2 + 1;

    int     *bounds = arena_alloc(a, (size_t)out_size * 2 * sizeof *bounds, _Alignof(int));
    double  *pre    = arena_alloc(a, (size_t)out_size * (size_t)ksize * sizeof *pre,
                                  _Alignof(double));
    int32_t *kk     = arena_alloc(a, (size_t)out_size * (size_t)ksize * sizeof *kk,
                                  _Alignof(int32_t));
    if (bounds == NULL || pre == NULL || kk == NULL) return 0;

    double inv_filterscale = 1.0 / filterscale;
    for (int xx = 0; xx < out_size; xx++) {
        double center = ((double)xx + 0.5) * scale;
        double ww     = 0.0;

        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;

        double *k = pre + (size_t)xx * (size_t)ksize;
        int x = 0;
        for (; x < xmax; x++) {
            double w = bicubic_filter(((double)(x + xmin) - center + 0.5) * inv_filterscale);
            k[x] = w;
            ww  += w;
        }
        if (ww != 0.0)
            for (x = 0; x < xmax; x++) k[x] /= ww;
        for (x = xmax; x < ksize; x++) k[x] = 0.0;

        bounds[xx * 2 + 0] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }

    /* normalize_coeffs_8bpc: truncation, away from zero by the added half. */
    for (size_t i = 0; i < (size_t)out_size * (size_t)ksize; i++) {
        double v = pre[i] * (double)(1 << PRECISION_BITS);
        kk[i] = (int32_t)(pre[i] < 0 ? v - 0.5 : v + 0.5);
    }

    *boundsp = bounds;
    *kkp     = kk;
    return ksize;
}

static void resample_horizontal(uint8_t *out, int out_w, int rows,
                                const uint8_t *in, int in_w,
                                int ksize, const int *bounds, const int32_t *kk)
{
    for (int y = 0; y < rows; y++) {
        const uint8_t *lin  = in  + (size_t)y * (size_t)in_w  * 3;
        uint8_t       *lout = out + (size_t)y * (size_t)out_w * 3;
        for (int x = 0; x < out_w; x++) {
            int xmin = bounds[x * 2 + 0], xmax = bounds[x * 2 + 1];
            const int32_t *k = kk + (size_t)x * (size_t)ksize;
            int64_t s0 = 1 << (PRECISION_BITS - 1), s1 = s0, s2 = s0;
            for (int i = 0; i < xmax; i++) {
                const uint8_t *p = lin + (size_t)(xmin + i) * 3;
                s0 += (int64_t)p[0] * k[i];
                s1 += (int64_t)p[1] * k[i];
                s2 += (int64_t)p[2] * k[i];
            }
            lout[x * 3 + 0] = clip8(s0);
            lout[x * 3 + 1] = clip8(s1);
            lout[x * 3 + 2] = clip8(s2);
        }
    }
}

static void resample_vertical(uint8_t *out, int out_h, int w,
                              const uint8_t *in,
                              int ksize, const int *bounds, const int32_t *kk)
{
    for (int y = 0; y < out_h; y++) {
        int ymin = bounds[y * 2 + 0], ymax = bounds[y * 2 + 1];
        const int32_t *k = kk + (size_t)y * (size_t)ksize;
        uint8_t *lout = out + (size_t)y * (size_t)w * 3;
        for (int x = 0; x < w; x++) {
            int64_t s0 = 1 << (PRECISION_BITS - 1), s1 = s0, s2 = s0;
            for (int i = 0; i < ymax; i++) {
                const uint8_t *p = in + ((size_t)(ymin + i) * (size_t)w + (size_t)x) * 3;
                s0 += (int64_t)p[0] * k[i];
                s1 += (int64_t)p[1] * k[i];
                s2 += (int64_t)p[2] * k[i];
            }
            lout[x * 3 + 0] = clip8(s0);
            lout[x * 3 + 1] = clip8(s1);
            lout[x * 3 + 2] = clip8(s2);
        }
    }
}

void tc_image_resized_size(int w, int h, int target, int *out_w, int *out_h)
{
    int shorter = w <= h ? w : h;
    int longer  = w <= h ? h : w;
    /* int(target * long / short): Python truncates toward zero, and the
     * product is exact before the division. Rounding here instead would
     * disagree with torchvision on roughly half of all input sizes.
     *
     * The multiply is done in double, not int: `target * longer` as an int
     * overflows for large-but-accepted inputs (65535 * 65535 > INT_MAX), which
     * is undefined behaviour, and the callers only bound each factor by
     * MAX_DIM. Every product that matters is well under 2^53, so the double is
     * exact and truncation still lands where Python's does. */
    int new_long = (int)((double)target * (double)longer / (double)shorter);
    if (w <= h) { *out_w = target;   *out_h = new_long; }
    else        { *out_w = new_long; *out_h = target;   }
}

bool tc_image_resize_bicubic(uint8_t *dst, int dw, int dh,
                             const uint8_t *src, int sw, int sh,
                             arena_t *scratch)
{
    if (dw <= 0 || dh <= 0 || sw <= 0 || sh <= 0) return false;
    if (dw > MAX_DIM || dh > MAX_DIM || sw > MAX_DIM || sh > MAX_DIM) return false;

    bool need_h = dw != sw, need_v = dh != sh;
    if (!need_h && !need_v) {
        memcpy(dst, src, (size_t)sw * (size_t)sh * 3);
        return true;
    }

    size_t mark = arena_mark(scratch);
    bool ok = true;

    const uint8_t *cur = src;
    int cur_w = sw;

    if (need_h) {
        /* Straight into dst when no vertical pass follows: dh == sh there. */
        uint8_t *tmp = dst;
        if (need_v) {
            tmp = arena_alloc(scratch, (size_t)dw * (size_t)sh * 3, 1);
            if (tmp == NULL) ok = false;
        }
        if (ok) {
            int *bounds; int32_t *kk;
            int ksize = precompute_coeffs(sw, dw, scratch, &bounds, &kk);
            if (ksize == 0) ok = false;
            else {
                resample_horizontal(tmp, dw, sh, src, sw, ksize, bounds, kk);
                cur = tmp;
                cur_w = dw;
            }
        }
    }
    if (ok && need_v) {
        int *bounds; int32_t *kk;
        int ksize = precompute_coeffs(sh, dh, scratch, &bounds, &kk);
        if (ksize == 0) ok = false;
        else resample_vertical(dst, dh, cur_w, cur, ksize, bounds, kk);
    }

    arena_release(scratch, mark);
    return ok;
}

void tc_image_center_crop(uint8_t *dst, int cw, int ch,
                          const uint8_t *src, int sw, int sh)
{
    if (cw <= 0 || ch <= 0 || sw < cw || sh < ch) return;   /* caller's contract */

    /* Python's round() is round-half-to-even, and so is C's rint() under the
     * default rounding mode. int() of it then truncates nothing, the value
     * being integral already. */
    int top  = (int)rint((double)(sh - ch) / 2.0);
    int left = (int)rint((double)(sw - cw) / 2.0);

    for (int y = 0; y < ch; y++)
        memcpy(dst + (size_t)y * (size_t)cw * 3,
               src + ((size_t)(top + y) * (size_t)sw + (size_t)left) * 3,
               (size_t)cw * 3);
}

void tc_image_to_tensor(float *out, const uint8_t *rgb, int w, int h,
                        const float mean[3], const float std[3])
{
    size_t plane = (size_t)w * (size_t)h;
    for (int c = 0; c < 3; c++) {
        float m = mean[c], s = std[c];
        for (size_t i = 0; i < plane; i++) {
            float v = (float)rgb[i * 3 + (size_t)c] / 255.0f;
            out[(size_t)c * plane + i] = (v - m) / s;
        }
    }
}

bool tc_image_preprocess(float *out, const uint8_t *rgb, int w, int h,
                         int target, const float mean[3], const float std[3],
                         arena_t *scratch, char err[128])
{
    if (w <= 0 || h <= 0 || w > MAX_DIM || h > MAX_DIM) {
        snprintf(err, 128, "image is %dx%d", w, h);
        return false;
    }
    if (target <= 0 || target > MAX_DIM) {
        snprintf(err, 128, "target size is %d", target);
        return false;
    }
    for (int c = 0; c < 3; c++) {
        if (!(std[c] > 0.0f)) {
            snprintf(err, 128, "std[%d] is %g — cannot normalize", c, (double)std[c]);
            return false;
        }
    }

    int rw, rh;
    tc_image_resized_size(w, h, target, &rw, &rh);
    if (rw < target || rh < target) {
        snprintf(err, 128, "resize of %dx%d gave %dx%d, smaller than the %d crop",
                 w, h, rw, rh, target);
        return false;
    }

    size_t mark = arena_mark(scratch);
    uint8_t *resized = arena_alloc(scratch, (size_t)rw * (size_t)rh * 3, 1);
    uint8_t *cropped = arena_alloc(scratch, (size_t)target * (size_t)target * 3, 1);
    if (resized == NULL || cropped == NULL) {
        snprintf(err, 128, "scratch exhausted: %dx%d resize needs %zu bytes",
                 rw, rh, (size_t)rw * (size_t)rh * 3);
        arena_release(scratch, mark);
        return false;
    }
    if (!tc_image_resize_bicubic(resized, rw, rh, rgb, w, h, scratch)) {
        snprintf(err, 128, "resize %dx%d -> %dx%d failed", w, h, rw, rh);
        arena_release(scratch, mark);
        return false;
    }
    tc_image_center_crop(cropped, target, target, resized, rw, rh);
    tc_image_to_tensor(out, cropped, target, target, mean, std);
    arena_release(scratch, mark);
    err[0] = '\0';
    return true;
}
