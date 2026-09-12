/* image.h — pixels to the tensor the encoder takes.
 *
 * `tc_vit_encode` deliberately refuses to preprocess: it takes an already
 * normalized [3, S, S] tensor so that a preprocessing bug can never be
 * mistaken for a kernel bug. This is the other half — and it is the half that
 * decides whether the C engine and PyTorch are measuring the same thing at all.
 *
 * **This is not "a bicubic resize". It is PIL's**, reimplemented from
 * `Resample.c` and gated bit-for-bit against it, because the pipeline it has to
 * match is open_clip's:
 *
 *     Resize(224, BICUBIC) -> CenterCrop(224) -> RGB -> ToTensor -> Normalize
 *
 * The reason to go this far: PIL resamples 8-bit images in 22-bit fixed point
 * and clips to a byte after *each* pass, so a float bicubic — however
 * principled — lands up to 1/255 away per channel. Divided by a CLIP std of
 * ~0.26 that is ~1.4e-2 in tensor space, which is 500x the f16 weight cost this
 * engine is built to measure (2.5e-5 on the embedding). A preprocessing
 * mismatch of that size does not look like a bug; it looks like a quantization
 * result. So the arithmetic is matched exactly and the gate is equality, not a
 * tolerance.
 *
 * Every stage is separately callable so the gate can localize a failure, and
 * so that the resize can be checked against PIL on images that never touch the
 * encoder.
 */
#ifndef TC_IMAGE_H
#define TC_IMAGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "arena.h"

/* Pixels are 8-bit RGB, row-major, 3 bytes per pixel, no padding: the layout
 * `Image.open(...).convert("RGB").tobytes()` produces. */

/* torchvision's Resize(size) with a scalar: the SHORT side becomes `target`
 * and the long side is int(target * long / short) — truncated, not rounded. */
void tc_image_resized_size(int w, int h, int target, int *out_w, int *out_h);

/* PIL's `Image.resize((dw, dh), BICUBIC)` for an 8-bit RGB image: two passes
 * (horizontal then vertical) in 22-bit fixed point, each clipped to a byte, a
 * pass skipped entirely when that dimension does not change. Uses `scratch`
 * for coefficients and the intermediate image, and releases it before
 * returning. False only if scratch cannot supply the memory. */
bool tc_image_resize_bicubic(uint8_t *dst, int dw, int dh,
                             const uint8_t *src, int sw, int sh,
                             arena_t *scratch);

/* torchvision's CenterCrop: offsets are round-half-to-EVEN of (in - out)/2,
 * which is what Python's round() does and what C's rint() does by default.
 * The source must be at least as large as the crop in both dimensions. */
void tc_image_center_crop(uint8_t *dst, int cw, int ch,
                          const uint8_t *src, int sw, int sh);

/* ToTensor + Normalize in one pass: HWC bytes to CHW fp32,
 * out[c][y][x] = (px/255 - mean[c]) / std[c], in that order and in fp32, so
 * the rounding matches torchvision's sub_() then div_(). */
void tc_image_to_tensor(float *out, const uint8_t *rgb, int w, int h,
                        const float mean[3], const float std[3]);

/* The whole pipeline: resize shortest side to `target`, centre crop
 * target x target, normalize. `out` receives 3 * target * target floats.
 * Fails, with a reason, rather than guessing on a degenerate input. */
bool tc_image_preprocess(float *out, const uint8_t *rgb, int w, int h,
                         int target, const float mean[3], const float std[3],
                         arena_t *scratch, char err[128]);

#endif /* TC_IMAGE_H */
