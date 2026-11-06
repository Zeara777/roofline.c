#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif

#include "pool.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>
#include <unistd.h>

/* Atomic loads a worker spins on `gen` before it gives up and sleeps on the
 * condition variable. In a forward pass the gap between two jobs is the serial
 * work between them — a layernorm, a GELU — and spinning through a gap that
 * short saves the ~tens of microseconds a condvar wake costs on macOS. Past
 * it, the worker sleeps so that an idle pool costs nothing. The count is a
 * budget, not a measurement; roughly 100 us of spinning on this M1. */
#define SPIN_BEFORE_SLEEP (1u << 17)

struct tc_pool {
    int              n;          /* threads, caller included                 */
    pthread_t       *tid;        /* n - 1 workers                            */

    /* The job. Written by the caller before `gen` is bumped (release), read by
     * workers after they observe the bump (acquire). The caller does not
     * return from tc_pool_run until every worker has checked in, so no worker
     * can be reading one job while the next is being written. */
    tc_pool_fn       fn;
    void            *ctx;
    int              n_chunks;
    atomic_int       next;       /* next chunk to claim                      */
    atomic_int       done;       /* workers finished with the current job    */

    /* Job generation, bumped once per tc_pool_run. Workers spin on it without
     * the mutex; the mutex and condvar exist only for the sleep path. */
    atomic_uint      gen;
    pthread_mutex_t  mu;
    pthread_cond_t   cv;
    int              sleepers;   /* under mu                                 */
    bool             quit;       /* under mu                                 */
};

/* Claim chunks until none are left. Shared by workers and the caller. */
static void run_chunks(tc_pool_t *p, int tid)
{
    for (;;) {
        const int c = atomic_fetch_add_explicit(&p->next, 1, memory_order_relaxed);
        if (c >= p->n_chunks) return;
        p->fn(p->ctx, c, tid);
    }
}

typedef struct { tc_pool_t *pool; int tid; } worker_arg_t;

static void *worker(void *arg)
{
    worker_arg_t a = *(worker_arg_t *)arg;
    free(arg);
    tc_pool_t *p = a.pool;
    unsigned seen = 0;

    for (;;) {
        /* Wait for a generation other than the one already served. */
        unsigned g = seen;
        for (unsigned spins = 0; spins < SPIN_BEFORE_SLEEP; spins++) {
            g = atomic_load_explicit(&p->gen, memory_order_acquire);
            if (g != seen) break;
        }
        if (g == seen) {
            pthread_mutex_lock(&p->mu);
            p->sleepers++;
            while (!p->quit &&
                   (g = atomic_load_explicit(&p->gen, memory_order_acquire)) == seen)
                pthread_cond_wait(&p->cv, &p->mu);
            p->sleepers--;
            const bool quit = p->quit;
            pthread_mutex_unlock(&p->mu);
            if (quit) return NULL;
        }
        seen = g;

        run_chunks(p, a.tid);
        atomic_fetch_add_explicit(&p->done, 1, memory_order_release);
    }
}

tc_pool_t *tc_pool_create(int n_threads)
{
    if (n_threads < 1) return NULL;
    tc_pool_t *p = calloc(1, sizeof *p);
    if (p == NULL) return NULL;
    p->n = n_threads;
    atomic_init(&p->next, 0);
    atomic_init(&p->done, 0);
    atomic_init(&p->gen, 0);
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv, NULL);

    if (n_threads > 1) {
        p->tid = calloc((size_t)(n_threads - 1), sizeof *p->tid);
        if (p->tid == NULL) { tc_pool_destroy(p); return NULL; }
    }
    for (int i = 1; i < n_threads; i++) {
        worker_arg_t *a = malloc(sizeof *a);
        if (a == NULL) { p->n = i; tc_pool_destroy(p); return NULL; }
        a->pool = p;
        a->tid = i;
        if (pthread_create(&p->tid[i - 1], NULL, worker, a) != 0) {
            free(a);
            p->n = i;                       /* join only the ones that exist */
            tc_pool_destroy(p);
            return NULL;
        }
    }
    return p;
}

void tc_pool_destroy(tc_pool_t *p)
{
    if (p == NULL) return;
    pthread_mutex_lock(&p->mu);
    p->quit = true;
    pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);
    /* A worker still spinning sees quit only once it sleeps; the broadcast
     * above is for those already asleep, and the mutex round trip in the
     * sleep path makes the flag visible to the rest. */
    for (int i = 1; i < p->n; i++) pthread_join(p->tid[i - 1], NULL);
    pthread_cond_destroy(&p->cv);
    pthread_mutex_destroy(&p->mu);
    free(p->tid);
    free(p);
}

int tc_pool_size(const tc_pool_t *p)
{
    return p == NULL ? 1 : p->n;
}

void tc_pool_run(tc_pool_t *p, tc_pool_fn fn, void *ctx, int n_chunks)
{
    if (n_chunks <= 0) return;
    if (p == NULL || p->n == 1) {
        for (int c = 0; c < n_chunks; c++) fn(ctx, c, 0);
        return;
    }

    p->fn = fn;
    p->ctx = ctx;
    p->n_chunks = n_chunks;
    atomic_store_explicit(&p->next, 0, memory_order_relaxed);
    atomic_store_explicit(&p->done, 0, memory_order_relaxed);

    /* Publish. The mutex is taken on every run, not only when someone sleeps:
     * a worker decides to sleep by re-reading `gen` UNDER the mutex, so a bump
     * made under the same mutex can never slip between its check and its
     * wait. Uncontended, the lock is tens of nanoseconds against chunks of
     * tens of microseconds. */
    pthread_mutex_lock(&p->mu);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
    if (p->sleepers > 0) pthread_cond_broadcast(&p->cv);
    pthread_mutex_unlock(&p->mu);

    run_chunks(p, 0);

    /* Every worker checks in once per job, with or without a chunk — that is
     * what makes the job fields safe to overwrite on the next run. */
    while (atomic_load_explicit(&p->done, memory_order_acquire) < p->n - 1) {}
}

int tc_pool_default_threads(void)
{
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
}
