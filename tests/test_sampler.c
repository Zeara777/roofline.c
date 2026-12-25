/* Gate for the sampler (src/sampler.c).
 *
 * Three kinds of evidence: the random stream against splitmix64's published
 * output, distributions small enough to work out by hand against long runs of
 * draws, and the heap's nucleus against a plain sort of everything. The seeds
 * are fixed, so the statistical checks give the same answer every time. */
#include "tt.h"
#include "arena.h"
#include "sampler.h"

#include <math.h>

static arena_t S;

static void section_stream(void)
{
    /* The reference sequence for seed 1234567. */
    static const uint64_t WANT[5] = { 6457827717110365317ull, 3203168211198807973ull,
        9817491932198370423ull, 4593380528125082431ull, 16408922859458223821ull };
    uint64_t st = 1234567;
    for (int i = 0; i < 5; i++) CHECK_EQ_U(tc_splitmix64(&st), WANT[i]);
}

static void section_greedy(void)
{
    tc_sampler_t s;
    CHECK(tc_sampler_init(&s, 0.0f, 1.0f, 7));
    const float x[6] = { -3.0f, 2.0f, 5.0f, 5.0f, -INFINITY, 1.0f };
    arena_t none = { 0 };                   /* greedy allocates nothing */
    CHECK(tc_sample(&s, x, 6, NULL, &none) == 2);           /* lowest id on a tie */
    const uint8_t a[6] = { 1, 1, 0, 0, 1, 1 }, only[6] = { 0, 0, 0, 0, 1, 0 }, nil[6] = { 0 };
    CHECK(tc_sample(&s, x, 6, a, &none) == 1);
    CHECK(tc_sample(&s, x, 6, only, &none) == -1);          /* allowed, but -inf */
    CHECK(tc_sample(&s, x, 6, nil, &none) == -1);
    CHECK(tc_sample(&s, x, 0, NULL, &none) == -1);
    CHECK_EQ_U(s.state, 7);                 /* and draws nothing */

    float bad[3] = { 1.0f, NAN, 2.0f };
    CHECK(tc_sample(&s, bad, 3, NULL, &S) == -1);
    bad[1] = INFINITY;
    CHECK(tc_sample(&s, bad, 3, NULL, &S) == -1);
    const uint8_t skip[3] = { 1, 0, 1 };
    CHECK(tc_sample(&s, bad, 3, skip, &S) == 2);            /* forbidden, so not looked at */
}

static void section_settings(void)
{
    tc_sampler_t s = { 9.0f, 9.0f, 9 };
    static const float BAD[][2] = { { -1.0f, 1.0f }, { NAN, 1.0f }, { INFINITY, 1.0f },
                                    { 1.0f, 0.0f }, { 1.0f, 1.5f }, { 1.0f, NAN }, { 1.0f, -0.5f } };
    for (size_t i = 0; i < sizeof BAD / sizeof BAD[0]; i++)
        CHECK(!tc_sampler_init(&s, BAD[i][0], BAD[i][1], 1));
    CHECK(s.temperature == 9.0f && s.state == 9);
    CHECK(tc_sampler_init(&s, 1.0f, 1.0f, 1));
    arena_t none = { 0 };
    const float x[2] = { 0.0f, 0.0f };
    CHECK(tc_sample(&s, x, 2, NULL, &none) == -1);          /* no scratch */
}

/* p = 1/2, 1/4, 1/8, 1/8, in shuffled ids. Expected frequencies by hand. */
static void frequencies(const char *what, float temp, float top_p, const uint8_t *allowed,
                        const double want[4])
{
    const int N = 200000;
    const float x[4] = { logf(0.125f), logf(0.5f), logf(0.125f), logf(0.25f) };
    tc_sampler_t s;
    CHECK(tc_sampler_init(&s, temp, top_p, 42));
    int hits[4] = { 0 }, outside = 0;
    for (int i = 0; i < N; i++) {
        const int32_t id = tc_sample(&s, x, 4, allowed, &S);
        if (id >= 0 && id < 4) hits[id]++;
        else outside++;
    }
    CHECK_EQ_U(outside, 0);
    double worst = 0.0;
    for (int i = 0; i < 4; i++) {
        const double sd = sqrt(want[i] * (1.0 - want[i]) / N), got = (double)hits[i] / N;
        if (sd == 0.0) CHECK(got == want[i]);               /* never, or always */
        else worst = fmax(worst, fabs(got - want[i]) / sd);
    }
    printf("     %-34s worst %.2f standard errors off\n", what, worst);
    CHECK(worst < 4.0);
}

static void section_distribution(void)
{
    printf("   200,000 draws from p = {1/8, 1/2, 1/8, 1/4}\n");
    frequencies("temperature 1", 1.0f, 1.0f, NULL, (double[4]){ 0.125, 0.5, 0.125, 0.25 });
    /* the squares are 1, 16, 1 and 4 sixty-fourths, 22 in all */
    frequencies("temperature 1/2", 0.5f, 1.0f, NULL,
                (double[4]){ 1.0 / 22, 16.0 / 22, 1.0 / 22, 4.0 / 22 });
    frequencies("top_p 0.45: the first alone", 1.0f, 0.45f, NULL, (double[4]){ 0, 1, 0, 0 });
    frequencies("top_p 0.6: the crossing one too", 1.0f, 0.6f, NULL,
                (double[4]){ 0, 2.0 / 3, 0, 1.0 / 3 });
    /* the two 1/8 tie; the lower id is ranked first */
    frequencies("top_p 0.8: a tie, lower id kept", 1.0f, 0.8f, NULL,
                (double[4]){ 1.0 / 7, 4.0 / 7, 0, 2.0 / 7 });
    frequencies("the largest forbidden", 1.0f, 1.0f, (uint8_t[4]){ 1, 0, 1, 1 },
                (double[4]){ 0.25, 0, 0.25, 0.5 });
}

/* The definition done the obvious way: sort everything, cut, walk. */
typedef struct { double p; int32_t id; } ref_t;

static int by_rank(const void *a, const void *b)
{
    const ref_t *x = a, *y = b;
    if (x->p != y->p) return x->p > y->p ? -1 : 1;
    return x->id < y->id ? -1 : 1;
}

static int32_t ref_sample(const float *x, int n, double temp, double top_p, uint64_t *st)
{
    static ref_t r[1000];
    double mx = -HUGE_VAL, total = 0.0, mass = 0.0, run = 0.0;
    for (int i = 0; i < n; i++) mx = fmax(mx, (double)x[i]);
    for (int i = 0; i < n; i++) {
        r[i] = (ref_t){ exp(((double)x[i] - mx) / temp), i };
        total += r[i].p;
    }
    qsort(r, (size_t)n, sizeof r[0], by_rank);
    int keep = 0;
    while (keep < n && mass < top_p * total) mass += r[keep++].p;
    const double at = (double)(tc_splitmix64(st) >> 11) / 9007199254740992.0 * mass;
    for (int i = 0; i < keep; i++) {
        run += r[i].p;
        if (run > at) return r[i].id;
    }
    return r[keep - 1].id;
}

static void section_against_sort(void)
{
    static const float TEMP[] = { 0.2f, 0.7f, 1.0f, 2.5f }, TOP[] = { 0.1f, 0.5f, 0.9f, 0.999f, 1.0f };
    uint64_t rng = 99;
    float x[1000];
    int differ = 0, runs = 0;
    for (int k = 0; k < 4000; k++) {
        const int n = 1 + (int)(tc_splitmix64(&rng) % 1000);
        /* one run in four on a coarse grid, for ties */
        for (int i = 0; i < n; i++) {
            const double u = (double)(tc_splitmix64(&rng) >> 11) * 0x1.0p-53;
            x[i] = (float)(k % 4 == 0 ? floor(u * 6.0) : u * 20.0 - 10.0);
        }
        tc_sampler_t s;
        const float temp = TEMP[k % 4], top = TOP[k % 5];
        CHECK(tc_sampler_init(&s, temp, top, (uint64_t)k));
        uint64_t st = (uint64_t)k;
        differ += tc_sample(&s, x, n, NULL, &S) != ref_sample(x, n, (double)temp, (double)top, &st);
        CHECK_EQ_U(s.state, st);            /* one number per draw */
        runs++;
    }
    CHECK_EQ_U(differ, 0);
    CHECK_EQ_U(arena_used(&S), 0);
    printf("   %d random cases, ties included: the same token as a full sort\n", runs);
}

static void section_seed(void)
{
    float x[50];
    for (int i = 0; i < 50; i++) x[i] = (float)(i % 7) * 0.3f;
    int32_t a[64], b[64], c[64];
    tc_sampler_t s;
    int32_t *const run[3] = { a, b, c };
    static const uint64_t SEED[3] = { 5, 5, 6 };
    for (int k = 0; k < 3; k++) {
        CHECK(tc_sampler_init(&s, 1.0f, 0.95f, SEED[k]));
        for (int i = 0; i < 64; i++) run[k][i] = tc_sample(&s, x, 50, NULL, &S);
    }
    CHECK(memcmp(a, b, sizeof a) == 0);
    CHECK(memcmp(a, c, sizeof a) != 0);
}

int main(void)
{
    S = arena_create(1u << 20, "scratch");
    CHECK(arena_ok(&S));
    section_stream();
    section_greedy();
    section_settings();
    section_distribution();
    section_against_sort();
    section_seed();
    arena_destroy(&S);
    TT_DONE();
}
