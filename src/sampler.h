/* sampler.h — logits to one token id.
 *
 * Greedy when the temperature is 0: the largest logit, the lowest id on a tie.
 * Otherwise a draw from the nucleus, defined in this order:
 *
 *   1. p[i] = exp((logit[i] - max) / temperature), over the allowed tokens
 *   2. rank by p, the lower id first on a tie
 *   3. keep the shortest prefix of that ranking whose mass is at least
 *      top_p times the total (the token that crosses the line is kept)
 *   4. draw from the kept tokens in proportion to p
 *
 * Temperature comes before top_p. Some engines apply them the other way round,
 * which gives another distribution for the same two numbers.
 *
 * The random stream is splitmix64 from the caller's seed, one number per draw,
 * so a run is repeatable from (model, prompt, settings, seed). Greedy uses none.
 */
#ifndef TC_SAMPLER_H
#define TC_SAMPLER_H

#include <stdbool.h>
#include <stdint.h>

#include "arena.h"

typedef struct {
    float    temperature;           /* 0: greedy                              */
    float    top_p;                 /* in (0, 1]; 1 keeps everything          */
    uint64_t state;
} tc_sampler_t;

/* False, leaving *s alone, for a temperature that is negative or not finite,
 * or a top_p outside (0, 1]. */
bool tc_sampler_init(tc_sampler_t *s, float temperature, float top_p, uint64_t seed);

/* One token id from n logits. `allowed` is NULL, or n bytes where 0 forbids a
 * token. scratch is used and released; greedy needs none.
 *
 * Returns -1 when there is no answer: no token is allowed (or all allowed ones
 * are -inf), an allowed logit is NaN or +inf, or scratch ran out. A NaN means the forward
 * went wrong, and picking some token anyway would hide it. */
int32_t tc_sample(tc_sampler_t *s, const float *logits, int n,
                  const uint8_t *allowed, arena_t *scratch);

/* The next number of the stream: splitmix64. */
uint64_t tc_splitmix64(uint64_t *state);

#endif /* TC_SAMPLER_H */
