#include "sampler.h"

#include <math.h>
#include <stddef.h>

uint64_t tc_splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

bool tc_sampler_init(tc_sampler_t *s, float temperature, float top_p, uint64_t seed)
{
    if (!isfinite(temperature) || temperature < 0.0f) return false;
    if (!(top_p > 0.0f && top_p <= 1.0f)) return false;
    *s = (tc_sampler_t){ temperature, top_p, seed };
    return true;
}

typedef struct { double p; int32_t id; } cand_t;

/* a ranks before b */
static bool before(const cand_t *a, const cand_t *b)
{
    return a->p != b->p ? a->p > b->p : a->id < b->id;
}

static void sift_down(cand_t *h, size_t n, size_t i)
{
    const cand_t x = h[i];
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= n) break;
        if (c + 1 < n && before(&h[c + 1], &h[c])) c++;
        if (!before(&h[c], &x)) break;
        h[i] = h[c];
        i = c;
    }
    h[i] = x;
}

int32_t tc_sample(tc_sampler_t *s, const float *logits, int n,
                  const uint8_t *allowed, arena_t *scratch)
{
    /* The largest logit is the greedy answer and the softmax's reference. */
    int32_t best = -1;
    size_t count = 0;
    for (int32_t i = 0; i < n; i++) {
        if (allowed != NULL && !allowed[i]) continue;
        if (isnan(logits[i]) || (isinf(logits[i]) && logits[i] > 0.0f)) return -1;
        if (isinf(logits[i])) continue;
        count++;
        if (best < 0 || logits[i] > logits[best]) best = i;
    }
    if (best < 0 || s->temperature == 0.0f) return best;

    const size_t mark = arena_mark(scratch);
    cand_t *h = arena_alloc(scratch, count * sizeof *h, _Alignof(cand_t));
    if (h == NULL) return -1;

    double total = 0.0;
    size_t m = 0;
    for (int32_t i = 0; i < n; i++) {
        if ((allowed != NULL && !allowed[i]) || isinf(logits[i])) continue;
        const double p = exp(((double)logits[i] - (double)logits[best]) / (double)s->temperature);
        h[m++] = (cand_t){ p, i };
        total += p;
    }

    /* A heap rather than a sort: a nucleus is usually a few tokens of a
     * vocabulary of 10^5, and only those are ever put in order. Ranked tokens
     * collect at the end of the array, the first one last. */
    for (size_t i = m / 2; i-- > 0;) sift_down(h, m, i);
    const double line = (double)s->top_p * total;
    size_t left = m;
    double mass = 0.0;
    do {
        const cand_t top = h[0];
        h[0] = h[--left];
        if (left > 0) sift_down(h, left, 0);
        h[left] = top;
        mass += top.p;
    } while (left > 0 && mass < line);

    const double u = (double)(tc_splitmix64(&s->state) >> 11) * 0x1.0p-53;     /* [0, 1) */
    const double at = u * mass;
    double run = 0.0;
    int32_t pick = h[m - 1].id;
    for (size_t i = m; i-- > left;) {
        pick = h[i].id;                     /* the last one kept, if rounding */
        run += h[i].p;                      /* leaves run just short of at    */
        if (run > at) break;
    }
    arena_release(scratch, mark);
    return pick;
}
