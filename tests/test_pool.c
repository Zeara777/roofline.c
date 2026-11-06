/* Gate for the thread pool.
 *
 * What a pool can get wrong is narrow and nasty: a chunk run twice or not at
 * all, a result written by a worker that the caller reads before it lands, a
 * wake-up lost between "nothing to do" and "sleep", and a tid outside the
 * range the kernels index their scratch by. Each of those is a check here,
 * and the whole file runs under ThreadSanitizer in `make TSAN=1 test`, which
 * is the gate that sees the orderings a passing run merely got lucky on.
 *
 * Nothing here is timed. A pool's speed is a measurement for tc-flops.
 */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif

#include "tt.h"
#include "pool.h"

#include <stdatomic.h>
#include <stdint.h>
#include <time.h>

#define MAX_CHUNKS 4096

typedef struct {
    atomic_int hits[MAX_CHUNKS];   /* times each chunk ran                   */
    atomic_int bad_tid;            /* chunks that saw a tid out of range     */
    atomic_int tid_seen[64];       /* which tids did any work                */
    int        size;
    uint32_t  *out;                /* out[c] = f(c), written by whoever ran c */
} tally_t;

static uint32_t f_of(int c) { return (uint32_t)c * 2654435761u + 7u; }

/* Each chunk does ~10 us of real work so threads overlap in time rather than
 * one thread sweeping every chunk before the others wake. */
static void count_chunk(void *ctx, int chunk, int tid)
{
    tally_t *t = ctx;
    if (tid < 0 || tid >= t->size) atomic_fetch_add(&t->bad_tid, 1);
    else atomic_store(&t->tid_seen[tid], 1);
    volatile uint32_t spin = 0;
    for (int i = 0; i < 20000; i++) spin += (uint32_t)i;
    t->out[chunk] = f_of(chunk) + (spin - spin);
    atomic_fetch_add(&t->hits[chunk], 1);
}

static void reset(tally_t *t, int size)
{
    for (int i = 0; i < MAX_CHUNKS; i++) atomic_store(&t->hits[i], 0);
    for (int i = 0; i < 64; i++) atomic_store(&t->tid_seen[i], 0);
    atomic_store(&t->bad_tid, 0);
    t->size = size;
    for (int i = 0; i < MAX_CHUNKS; i++) t->out[i] = 0xFFFFFFFFu;
}

/* Every chunk exactly once, every result visible to the caller, no tid out of
 * range. Returns how many distinct tids did work. */
static int check_run(tally_t *t, int n_chunks)
{
    int once = 0, visible = 0;
    for (int c = 0; c < n_chunks; c++) {
        once    += atomic_load(&t->hits[c]) == 1;
        visible += t->out[c] == f_of(c);
    }
    for (int c = n_chunks; c < MAX_CHUNKS; c++) once += atomic_load(&t->hits[c]) == 0;
    CHECK_EQ_U(once, MAX_CHUNKS);
    CHECK_EQ_U(visible, n_chunks);
    CHECK_EQ_U(atomic_load(&t->bad_tid), 0);
    int tids = 0;
    for (int i = 0; i < 64; i++) tids += atomic_load(&t->tid_seen[i]);
    return tids;
}

int main(void)
{
    static tally_t t;
    static uint32_t out[MAX_CHUNKS];
    t.out = out;

    CHECK(tc_pool_default_threads() >= 1);
    CHECK(tc_pool_create(0) == NULL);
    CHECK(tc_pool_create(-4) == NULL);
    CHECK_EQ_U(tc_pool_size(NULL), 1);

    /* ---- NULL pool: inline, in order, on the caller ---- */
    reset(&t, 1);
    tc_pool_run(NULL, count_chunk, &t, 100);
    CHECK_EQ_U(check_run(&t, 100), 1);
    CHECK_EQ_U(atomic_load(&t.tid_seen[0]), 1);
    tc_pool_run(NULL, count_chunk, &t, 0);           /* nothing to do: a no-op */
    CHECK_EQ_U(check_run(&t, 100), 1);

    /* ---- a pool of one: no workers, same contract ---- */
    {
        tc_pool_t *p = tc_pool_create(1);
        CHECK(p != NULL);
        CHECK_EQ_U(tc_pool_size(p), 1);
        reset(&t, 1);
        tc_pool_run(p, count_chunk, &t, 37);
        CHECK_EQ_U(check_run(&t, 37), 1);
        tc_pool_destroy(p);
    }

    /* ---- real pools: every chunk once, results visible, tids in range ---- */
    static const int sizes[] = { 2, 3, 8 };
    for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) {
        tc_pool_t *p = tc_pool_create(sizes[s]);
        CHECK(p != NULL);
        if (p == NULL) continue;
        CHECK_EQ_U(tc_pool_size(p), sizes[s]);

        /* many chunks, ~40 ms of work: the workers woke and claimed some.
         * ">= 2", not "== size": whether every worker gets scheduled inside
         * one run is the OS's business — on a loaded machine one can sit out
         * the whole thing — and the contract is correctness, not that. The
         * count is printed so a pool that mostly runs on one thread is seen. */
        reset(&t, sizes[s]);
        tc_pool_run(p, count_chunk, &t, MAX_CHUNKS);
        int tids = check_run(&t, MAX_CHUNKS);
        CHECK(tids >= 2);
        printf("   pool of %d: %d threads took chunks\n", sizes[s], tids);

        /* fewer chunks than threads: the surplus threads check in and go
         * back to waiting, and the caller still returns */
        reset(&t, sizes[s]);
        tc_pool_run(p, count_chunk, &t, 1);
        check_run(&t, 1);

        /* zero chunks: a no-op, and the next run still works */
        tc_pool_run(p, count_chunk, &t, 0);
        reset(&t, sizes[s]);
        tc_pool_run(p, count_chunk, &t, 5);
        check_run(&t, 5);

        /* back-to-back jobs, the forward's pattern: 170-odd regions with no
         * gap. A lost generation, a chunk counter not reset, or a worker that
         * checks in twice shows up as a wrong count or a hang. */
        for (int r = 0; r < 500; r++) {
            reset(&t, sizes[s]);
            tc_pool_run(p, count_chunk, &t, 16);
            if (r % 100 == 0) check_run(&t, 16);
        }
        check_run(&t, 16);

        /* idle long enough for every worker to leave the spin loop and sleep
         * on the condvar, then run: the wake path, which a tight loop never
         * exercises. Twice, so the second sleep follows a wake. */
        for (int r = 0; r < 2; r++) {
            const struct timespec ms200 = { 0, 200000000 };
            nanosleep(&ms200, NULL);
            reset(&t, sizes[s]);
            tc_pool_run(p, count_chunk, &t, MAX_CHUNKS);
            tids = check_run(&t, MAX_CHUNKS);
            CHECK(tids >= 2);
            printf("   pool of %d, woken from sleep: %d threads took chunks\n",
                   sizes[s], tids);
        }

        tc_pool_destroy(p);
    }

    /* ---- destroy while workers are asleep, and while they are spinning ---- */
    {
        tc_pool_t *p = tc_pool_create(4);
        CHECK(p != NULL);
        const struct timespec ms200 = { 0, 200000000 };
        nanosleep(&ms200, NULL);
        tc_pool_destroy(p);                /* asleep: woken by the broadcast */
        p = tc_pool_create(4);
        CHECK(p != NULL);
        reset(&t, 4);
        tc_pool_run(p, count_chunk, &t, 64);
        tc_pool_destroy(p);                /* spinning: they find quit when they sleep */
    }
    tc_pool_destroy(NULL);

    TT_DONE();
}
