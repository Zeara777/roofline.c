/* ppm.h — the smallest honest way to get a photograph into the engine.
 *
 * The engine has no dependencies beyond libc, so it has no JPEG or PNG
 * decoder and is not going to grow one: those formats are a lot of attack
 * surface for a step that is not the research question. Binary Netpbm is the
 * format that needs no library — a 15-byte header and raw bytes — so the path
 * from a real photograph to an embedding is
 *
 *     sips -s format ... | magick ... | ffmpeg ...   ->  foo.ppm  ->  tc-encode
 *
 * with the conversion done by whatever the machine already has.
 *
 * Parsed strictly, on purpose. A loader that guesses turns an unreadable file
 * into silently wrong pixels, and wrong pixels here look exactly like a
 * quantization result (see image.h). So every field is checked and every
 * refusal names what was wrong.
 */
#ifndef TC_PPM_H
#define TC_PPM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "arena.h"

/* Largest dimension accepted, matching src/image.c so the two agree about what
 * is absurd rather than disagreeing halfway through a pipeline. */
#define TC_PPM_MAX_DIM 65535

/* Decode a binary Netpbm image held in memory:
 *
 *   P6  8-bit RGB
 *   P5  8-bit grayscale, expanded to RGB by replicating the sample — which is
 *       what PIL's convert("RGB") does for mode L, so the pipeline downstream
 *       sees what it would have seen through PIL.
 *
 * `*rgb` receives w*h*3 bytes allocated from `a`, row-major, 3 bytes per pixel,
 * no padding: the layout src/image.c takes. Returns false with a reason in
 * `err` — never a partial result.
 *
 * ASCII variants (P1/P2/P3) are refused rather than supported: they are a
 * different parser, and nothing produces them for photographs. */
bool tc_ppm_decode(const uint8_t *bytes, size_t n, arena_t *a,
                   uint8_t **rgb, int *w, int *h, char err[128]);

/* Same, reading `path` whole first. The file is read into `a` as well, so a
 * caller that wants the bytes back can mark/release around the call. */
bool tc_ppm_load(const char *path, arena_t *a,
                 uint8_t **rgb, int *w, int *h, char err[128]);

#endif /* TC_PPM_H */
