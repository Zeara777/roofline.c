/* tc-encode — a photograph in, an embedding out.
 *
 * The first end-to-end path through the engine that starts from a real file
 * rather than a fixture: decode (src/ppm.c) -> preprocess (src/image.c) ->
 * encode (src/vit.c). Everything before this could be checked against PyTorch's
 * own numbers; this is the part where the whole chain has to hold at once.
 *
 *   tc-encode model.gguf photo.ppm
 *   tc-encode model.gguf photo.ppm --compare model-f16.gguf
 *   tc-encode model.gguf photo.ppm --threads=1 --repeat=5
 *
 * `--threads` sizes the pool (default: every CPU the OS reports); the
 * embedding's bits do not depend on it. `--repeat` encodes the same pixels
 * that many times in one process and reports the times: the first forward
 * includes faulting the 1.1 GiB mapping in from disk, the rest are compute,
 * and on an 8 GiB machine only the rest are worth comparing. The repeats are
 * also checked against each other bit for bit.
 *
 * `--compare` is the reason this tool exists in the form it does. The accuracy
 * gate in tests/test_vit.c deliberately runs against an F32 export, so that its
 * tolerances mean "kernel bug" and not "f16 rounding". That leaves the cost of
 * f16 unmeasured — and an unmeasured cost tends to become a hidden allowance.
 * So: encode the same pixels with two files and print the difference. It is a
 * measurement, reported, rather than a number folded into a threshold.
 *
 * Cosine is the figure to read. A prototype classifier compares cosines, so an
 * embedding that is off in scale but not direction classifies identically.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "arena.h"
#include "image.h"
#include "pool.h"
#include "ppm.h"
#include "vit.h"

#define DIM  "\033[2m"
#define BOLD "\033[1m"
#define RST  "\033[0m"

static bool g_color = true;
static const char *dim(void)  { return g_color ? DIM  : ""; }
static const char *bold(void) { return g_color ? BOLD : ""; }
static const char *rst(void)  { return g_color ? RST  : ""; }

static void usage(void)
{
    fprintf(stderr,
        "usage: tc-encode MODEL.gguf IMAGE.ppm [--compare OTHER.gguf]\n"
        "                 [--threads=N] [--repeat=N] [--no-color]\n"
        "\n"
        "  --threads=N  pool size, caller included (default: all CPUs online)\n"
        "  --repeat=N   encode N times in one process and report each time\n"
        "  IMAGE.ppm is a binary Netpbm file (P6 RGB or P5 grayscale, maxval 255).\n"
        "  Convert with whatever the machine has, e.g.\n"
        "      sips -s format bmp in.jpg --out /tmp/x.bmp   # macOS, then convert\n"
        "      magick in.jpg -depth 8 out.ppm\n"
        "      ffmpeg -i in.jpg -pix_fmt rgb24 out.ppm\n");
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* CPU seconds this process has used, every thread summed. Printed beside the
 * wall time because on this 8 GiB machine the two disagree for two reasons
 * that look alike from outside: a mapping that did not stay resident (wall
 * grows, CPU does not) and a thread the OS parked (same). With a pool, the
 * ratio is also the parallelism actually achieved. */
static double cpu_s(void)
{
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_utime.tv_sec + (double)ru.ru_utime.tv_usec * 1e-6
         + (double)ru.ru_stime.tv_sec + (double)ru.ru_stime.tv_usec * 1e-6;
}

/* Load a model and encode the already-normalized pixels. Returns false with the
 * reason already printed. */
static bool encode_with(const char *path, const float *px, float *emb, int *d_out,
                        double *secs, arena_t *weights, arena_t *scratch,
                        tc_pool_t *pool, const tc_vit_t **kept)
{
    tc_vit_t *m = ARENA_NEW(weights, tc_vit_t);
    if (!tc_vit_load(m, path, weights)) {
        fprintf(stderr, "tc-encode: %s\n", m->err);
        return false;
    }
    double t0 = now_s();
    if (!tc_vit_encode(m, px, emb, scratch, pool, NULL, NULL)) {
        fprintf(stderr, "tc-encode: encode failed on %s\n", path);
        return false;
    }
    *secs = now_s() - t0;
    *d_out = m->d_out;
    if (kept != NULL) *kept = m;
    return true;
}

int main(int argc, char **argv)
{
    const char *model = NULL, *image = NULL, *compare = NULL;
    int threads = tc_pool_default_threads(), repeat = 1;

    for (int i = 1; i < argc; i++) {
        const char *s = argv[i];
        if (strcmp(s, "--no-color") == 0)          g_color = false;
        else if (strcmp(s, "--compare") == 0) {
            if (i + 1 >= argc) { usage(); return 2; }
            compare = argv[++i];
        }
        else if (strncmp(s, "--compare=", 10) == 0) compare = s + 10;
        else if (strncmp(s, "--threads=", 10) == 0) threads = atoi(s + 10);
        else if (strncmp(s, "--repeat=", 9) == 0)   repeat = atoi(s + 9);
        else if (s[0] == '-')                       { usage(); return 2; }
        else if (model == NULL)                     model = s;
        else if (image == NULL)                     image = s;
        else                                        { usage(); return 2; }
    }
    if (model == NULL || image == NULL || threads < 1 || repeat < 1) { usage(); return 2; }

    tc_pool_t *pool = NULL;
    if (threads > 1) {
        pool = tc_pool_create(threads);
        if (pool == NULL) {
            fprintf(stderr, "tc-encode: cannot create a pool of %d threads\n", threads);
            return 1;
        }
    }

    /* An F32 model is used straight out of the mapping; an F16 one materializes
     * to fp32 and needs ~1.3 GB. Two of them, with --compare, is the worst
     * case — and a reservation costs nothing until it is written. */
    arena_t weights = arena_create(4ull << 30, "weights");
    arena_t scratch = arena_create(64ull << 20, "scratch");
    arena_t io      = arena_create(256ull << 20, "image");
    if (!arena_ok(&weights) || !arena_ok(&scratch) || !arena_ok(&io)) {
        fprintf(stderr, "tc-encode: cannot reserve arenas\n");
        return 1;
    }

    /* 1. decode */
    uint8_t *rgb = NULL;
    int w = 0, h = 0;
    char err[128];
    if (!tc_ppm_load(image, &io, &rgb, &w, &h, err)) {
        fprintf(stderr, "tc-encode: %s\n", err);
        return 1;
    }

    /* The model carries its own preprocessing constants, probed off the
     * checkpoint by the exporter. Using them rather than a constant in this
     * file is the same rule as everywhere else here: never assume what the
     * file can state. */
    tc_vit_t probe;
    if (!tc_vit_load(&probe, model, &weights)) {
        fprintf(stderr, "tc-encode: %s\n", probe.err);
        return 1;
    }

    printf("%s%s%s\n", bold(), image, rst());
    printf("  %dx%d RGB %s(%d bytes decoded)%s\n", w, h, dim(), w * h * 3, rst());

    int rw = 0, rh = 0;
    tc_image_resized_size(w, h, probe.image, &rw, &rh);
    printf("  resize %dx%d -> %dx%d, centre crop %d, CLIP mean/std from the file\n",
           w, h, rw, rh, probe.image);

    /* 2. preprocess */
    size_t npx = (size_t)3 * (size_t)probe.image * (size_t)probe.image;
    float *px = ARENA_ARRAY(&io, float, npx);
    double t_pre = now_s();
    if (!tc_image_preprocess(px, rgb, w, h, probe.image,
                             probe.mean, probe.std, &scratch, err)) {
        fprintf(stderr, "tc-encode: %s\n", err);
        return 1;
    }
    t_pre = now_s() - t_pre;

    double lo = (double)px[0], hi = (double)px[0], sum = 0.0;
    for (size_t i = 0; i < npx; i++) {
        double v = (double)px[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        sum += v;
    }
    printf("  tensor [3,%d,%d]  range %.3f..%.3f  mean %.4f  %s(%.1f ms)%s\n",
           probe.image, probe.image, lo, hi, sum / (double)npx,
           dim(), t_pre * 1e3, rst());

    /* 3. encode */
    printf("\n%s%s%s\n", bold(), model, rst());
    printf("  %d layers, width %d, %d tokens, projection %d%s%s%s\n",
           probe.n_layer, probe.d_model, probe.n_token, probe.d_out,
           dim(), probe.weight_bytes ? "  (f16 -> fp32)" : "  (fp32, zero-copy)", rst());

    float *emb = ARENA_ARRAY(&io, float, probe.d_out);
    float *emb_prev = ARENA_ARRAY(&io, float, probe.d_out);
    printf("  encoding, tc_gemm matmuls + tc_mha attention on %d thread%s,\n"
           "  reference norms and GELU...\n", threads, threads == 1 ? "" : "s");
    fflush(stdout);
    double t_enc = 0.0, t_best = 0.0, t_worst = 0.0, c_enc = 0.0, c_best = 0.0;
    bool same_bits = true;
    for (int r = 0; r < repeat; r++) {
        double t0 = now_s(), c0 = cpu_s();
        if (!tc_vit_encode(&probe, px, emb, &scratch, pool, NULL, NULL)) {
            fprintf(stderr, "tc-encode: encode failed\n");
            return 1;
        }
        double t = now_s() - t0, c = cpu_s() - c0;
        if (r == 0) {
            t_enc = t;
            c_enc = c;
        } else {
            if (r == 1 || t < t_best)  { t_best = t; c_best = c; }
            if (r == 1 || t > t_worst) t_worst = t;
            if (memcmp(emb, emb_prev, (size_t)probe.d_out * sizeof(float)) != 0)
                same_bits = false;
        }
        memcpy(emb_prev, emb, (size_t)probe.d_out * sizeof(float));
    }

    double norm = 0.0;
    for (int i = 0; i < probe.d_out; i++) norm += (double)emb[i] * (double)emb[i];
    norm = sqrt(norm);

    printf("  embedding[%d]  norm %.6f  %s(%.2f s wall, %.2f s cpu — the first forward "
           "faults the mapping in)%s\n", probe.d_out, norm, dim(), t_enc, c_enc, rst());
    if (repeat > 1) {
        printf("  %d more forwards: %s%.3f s best%s (%.2f s cpu, %.1fx), %.3f s worst, "
               "%s bit-identical\n", repeat - 1, bold(), t_best, rst(), c_best,
               c_best / t_best, t_worst, same_bits ? "all" : "NOT");
        if (!same_bits) {
            fprintf(stderr, "tc-encode: forwards differed — the determinism "
                            "rule (ARCHITECTURE.md §1) is broken\n");
            return 1;
        }
    }
    printf("  first 6: ");
    for (int i = 0; i < 6 && i < probe.d_out; i++) printf("%+.6f ", (double)emb[i]);
    printf("\n");

    /* 4. what another precision costs, measured rather than assumed */
    if (compare != NULL) {
        printf("\n%s%s%s\n", bold(), compare, rst());
        float *emb2 = ARENA_ARRAY(&io, float, probe.d_out);
        int d2 = 0;
        double t2 = 0.0;
        if (!encode_with(compare, px, emb2, &d2, &t2, &weights, &scratch, pool, NULL))
            return 1;
        if (d2 != probe.d_out) {
            fprintf(stderr, "tc-encode: projection dims differ (%d vs %d)\n",
                    d2, probe.d_out);
            return 1;
        }

        double dot = 0.0, n2 = 0.0, worst = 0.0;
        for (int i = 0; i < probe.d_out; i++) {
            dot += (double)emb[i] * (double)emb2[i];
            n2  += (double)emb2[i] * (double)emb2[i];
            double d = fabs((double)emb[i] - (double)emb2[i]);
            if (d > worst) worst = d;
        }
        n2 = sqrt(n2);
        double cosine = dot / (norm * n2);

        printf("  embedding[%d]  norm %.6f  %s(%.2f s)%s\n",
               d2, n2, dim(), t2, rst());
        printf("\n  %sthe cost of that file's precision, on this image%s\n",
               bold(), rst());
        printf("    cosine      %.9f\n", cosine);
        printf("    max |delta| %.3e\n", worst);
        printf("    norm ratio  %.6f\n", n2 / norm);
        printf("  %sOne image. A cost worth quoting is measured over a set of\n"
               "  them, and against task accuracy rather than cosine.%s\n",
               dim(), rst());
    }

    tc_pool_destroy(pool);
    arena_destroy(&io);
    arena_destroy(&scratch);
    arena_destroy(&weights);
    return 0;
}
