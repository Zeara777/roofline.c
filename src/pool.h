/* pool.h — the threading layer: a pool of worker threads that run one job at
 * a time, splitting it into chunks that any thread may claim.
 *
 * Why it exists: the forward is compute-bound at batch 1 (README: 128 flops
 * per byte against a ridge of ~7), and the chip's measured fp32 peak is
 * 4.3-4.5x one core's (`make flops`). One thread was the biggest remaining
 * multiple after the two stage-02 kernels. This is the thing that spends it.
 *
 * Why it does not change a single bit of any output: ARCHITECTURE.md §1 fixes
 * the reduction order of every element as a function of the shape alone, and
 * gemm.h and mha.h were written to that rule — threading partitions OUTPUT
 * ELEMENTS (columns of C, query rows of attention) and never splits a
 * reduction. So a chunk computes the same bits on whichever thread claims it,
 * and `tc_pool_run` on 1, 3 or 8 threads gives a memcmp-identical result. The
 * tests gate exactly that, which is a far stronger check than a tolerance.
 *
 * Why chunks are CLAIMED rather than assigned: this M1 has 4 performance and 4
 * efficiency cores, and the kernels run several times faster on the former.
 * Static partitioning into equal shares would leave the P cores idle while
 * the E cores finished theirs. With an atomic counter each thread takes the
 * next chunk when it is free, so a fast core simply does more of them. The
 * result is still deterministic — see above — only the timing is not.
 *
 * Contract:
 *   - One job at a time. tc_pool_run returns only when every chunk has run;
 *     a chunk function must not call tc_pool_run on the same pool (no
 *     nesting), and two threads must not call tc_pool_run on one pool.
 *   - The calling thread participates as tid 0; workers are 1..size-1. A
 *     chunk function receives its tid so it can own a slice of scratch.
 *   - NULL is a valid pool everywhere one is accepted, and means "run inline
 *     on the caller". So does a pool of size 1. Every kernel's single-thread
 *     path IS its threaded path with one claimant, not a second code path.
 *
 * Allocation: malloc, deliberately, not an arena. A pool owns OS threads, is
 * created once outside any forward pass and destroyed once; its lifetime is
 * not an arena's, and "no free() in the forward pass" (arena.h) still holds.
 */
#ifndef TC_POOL_H
#define TC_POOL_H

typedef struct tc_pool tc_pool_t;

/* Called once per chunk, on whichever thread claimed it. */
typedef void (*tc_pool_fn)(void *ctx, int chunk, int tid);

/* n_threads INCLUDES the calling thread: 1 creates no workers at all.
 * Returns NULL if n_threads < 1 or a thread could not be created. */
tc_pool_t *tc_pool_create(int n_threads);
void       tc_pool_destroy(tc_pool_t *p);

/* Threads that will run chunks, caller included. 1 for NULL. */
int tc_pool_size(const tc_pool_t *p);

/* Run fn(ctx, c, tid) for every c in [0, n_chunks), each exactly once, and
 * return when all have. Chunk order across threads is not specified; a job
 * that needs an order has split its reduction and is a bug under §1. */
void tc_pool_run(tc_pool_t *p, tc_pool_fn fn, void *ctx, int n_chunks);

/* The CPUs the OS reports online — the default thread count for a tool that
 * wants "all of them". At least 1. */
int tc_pool_default_threads(void);

#endif /* TC_POOL_H */
