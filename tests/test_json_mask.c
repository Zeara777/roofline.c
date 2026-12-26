/* Gate for constrained generation (src/json_mask.c).
 *
 *   the acceptor   the verdict of Python's json module on 4030 byte strings,
 *                  most of them one small edit from valid (json.gguf)
 *   the way out    from every state those strings reach, some byte brings the
 *                  end exactly one byte nearer and none brings it nearer than
 *                  that; so min_close is right, and nothing accepted is a dead end
 *   the mask       against tc_json_feed and the budget rule, token by token
 *   end to end     a random-weight model, whose own choices are noise, writes a
 *                  complete object at every seed and budget
 */
#include "tt.h"
#include "arena.h"
#include "gguf.h"
#include "json_mask.h"
#include "lm.h"
#include "sampler.h"

#include <limits.h>
#include <time.h>

static arena_t A, S;

static const void *data(const gguf_t *g, const char *name, uint64_t *n)
{
    const gguf_tensor_t *t = gguf_tensor(g, name);
    if (t == NULL || t->data == NULL) { fprintf(stderr, "  missing '%s'\n", name); exit(1); }
    *n = t->n_elem;
    return t->data;
}

/* What the best of the 256 next bytes leaves to do. */
static int best_step(const tc_json_t *j)
{
    int best = INT_MAX;
    for (int c = 0; c < 256; c++) {
        tc_json_t t = *j;
        const char b = (char)c;
        if (tc_json_feed(&t, &b, 1) && tc_json_min_close(&t) < best) best = tc_json_min_close(&t);
    }
    return best;
}

static void section_acceptor(void)
{
    gguf_t g;
    if (!gguf_open(&g, "tests/fixtures/json.gguf", &A)) { fprintf(stderr, "  %s\n", g.err); exit(1); }
    uint64_t n, m, k;
    const char *text = data(&g, "json.text", &n);
    const int32_t *off = data(&g, "json.text_off", &m), *valid = data(&g, "json.valid", &k);
    CHECK_EQ_U(m, k + 1);
    int wrong = 0, accepted = 0, states = 0, dead = 0;
    for (uint64_t i = 0; i < k; i++) {
        const char *s = text + off[i];
        const size_t len = (size_t)(off[i + 1] - off[i]);
        tc_json_t j;
        tc_json_init(&j, -1);
        size_t at = 0;
        while (at < len && tc_json_feed(&j, s + at, 1)) {
            at++;
            if (tc_json_done(&j)) continue;
            states++;
            if (best_step(&j) != tc_json_min_close(&j) - 1) dead++;
        }
        const bool ok = at == len && tc_json_done(&j);
        accepted += ok;
        if (ok != (valid[i] != 0)) {
            wrong++;
            fprintf(stderr, "  case %d: %s here, %s in Python: %.*s\n", (int)i,
                    ok ? "valid" : "invalid", valid[i] ? "valid" : "invalid", (int)len, s);
        }
        /* all at once is the same as byte by byte, and a refusal changes nothing */
        tc_json_t w, before;
        tc_json_init(&w, -1);
        before = w;
        const bool all = tc_json_feed(&w, s, len);
        CHECK(all == (at == len));
        CHECK(all ? w.st == j.st && w.depth == j.depth : w.st == before.st && w.depth == 0);
    }
    CHECK_EQ_U(wrong, 0);
    CHECK_EQ_U(dead, 0);
    CHECK(accepted > 1000);
    printf("   %d strings: Python's verdict on each (%d valid); %d states, each with a way out\n",
           (int)k, accepted, states);
    gguf_close(&g);
}

static void section_limits(void)
{
    tc_json_t j;
    tc_json_init(&j, -1);
    CHECK_EQ_U(tc_json_min_close(&j), 2);
    char deep[TC_JSON_MAX_DEPTH + 8] = "{\"a\":";
    size_t n = 5;
    while (n < TC_JSON_MAX_DEPTH + 4) deep[n++] = '[';      /* depth is now the limit */
    CHECK(tc_json_feed(&j, deep, n));
    CHECK_EQ_U(j.depth, TC_JSON_MAX_DEPTH);
    CHECK(!tc_json_feed(&j, "[", 1) && !tc_json_feed(&j, "{", 1));
    CHECK_EQ_U(tc_json_min_close(&j), TC_JSON_MAX_DEPTH);
    CHECK(tc_json_feed(&j, "0", 1));

    tc_json_init(&j, 0);
    CHECK(!tc_json_feed(&j, " ", 1) && !tc_json_feed(&j, "{ ", 2));
    CHECK(tc_json_feed(&j, "{\"a b\":1}", 9) && tc_json_done(&j));  /* a string's own space */
    tc_json_init(&j, 2);
    CHECK(tc_json_feed(&j, "  {\n\t\"a\"  :  1  ,", 17));   /* the run restarts */
    CHECK(tc_json_feed(&j, "  ", 2) && !tc_json_feed(&j, " ", 1));
    CHECK(tc_json_feed(&j, "\"b\":2}", 6) && tc_json_done(&j));
    CHECK(!tc_json_feed(&j, " ", 1) && tc_json_feed(&j, "", 0));
}

static void section_mask(const tc_tokenizer_t *t)
{
    static const char *const AT[] = { "", "{", "{\"", "{\"a", "{\"a\\", "{\"a\\u0", "{\"a\"", "{\"a\":",
        "{\"a\":1", "{\"a\":1.", "{\"a\":[", "{\"a\":[1,", "{\"a\":t", "{\"a\":\"\xE2", "{\"a\":{},", "{}" };
    static const int BUDGET[] = { INT_MAX, 40, 6, 3, 2, 1, 0 };
    uint8_t *mask = arena_alloc_or_die(&A, (size_t)t->n_vocab, 1);
    for (size_t i = 0; i < sizeof AT / sizeof AT[0]; i++)
        for (size_t b = 0; b < sizeof BUDGET / sizeof BUDGET[0]; b++) {
            tc_json_t j;
            tc_json_init(&j, 1);
            CHECK(tc_json_feed(&j, AT[i], strlen(AT[i])));
            memset(mask, 0xAA, (size_t)t->n_vocab);
            const int count = tc_json_mask(&j, t, BUDGET[b], mask);
            int want = 0, off = 0;
            for (int32_t id = 0; id < t->n_vocab; id++) {
                size_t n;
                const char *s = tc_tok_bytes(t, id, &n);
                tc_json_t k = j;
                const bool w = tc_json_done(&j) ? tc_tok_stop_why(t, id) != 0
                    : !tc_tok_is_special(t, id) && tc_json_feed(&k, s, n)
                      && tc_json_min_close(&k) <= BUDGET[b] - 1;
                want += w;
                off += mask[id] != (uint8_t)w;
            }
            CHECK(off == 0 && count == want);
            /* never stuck while the budget covers the way out */
            CHECK(count > 0 || BUDGET[b] < tc_json_min_close(&j));
        }
}

static void section_generation(void)
{
    tc_lm_t m;
    tc_tokenizer_t t;
    if (!tc_lm_load(&m, "tests/fixtures/lm.gguf", &A) || !tc_tok_load(&t, &m.gguf, &A)) {
        CHECK(false);
        return;
    }
    section_mask(&t);
    tc_lm_cache_t c;
    CHECK(tc_lm_cache_init(&c, &m, 128, &A));
    float *lg = arena_alloc_or_die(&A, (size_t)m.n_vocab * sizeof *lg, 64);
    uint8_t *mask = arena_alloc_or_die(&A, (size_t)m.n_vocab, 1);
    static const int BUDGET[] = { 2, 3, 5, 8, 20, 100 };
    int complete = 0, runs = 0, at_limit = 0;
    char sample[256] = "";
    for (int seed = 0; seed < 40; seed++)
        for (size_t b = 0; b < sizeof BUDGET / sizeof BUDGET[0]; b++) {
            tc_sampler_t s;
            tc_json_t j;
            CHECK(tc_sampler_init(&s, seed == 0 ? 0.0f : 1.5f, 1.0f, (uint64_t)seed));
            tc_json_init(&j, 1);
            c.n_past = 0;
            int32_t id = t.bos;
            int made = 0;
            size_t len = 0;
            char out[4096];
            bool ok = true;
            while (ok && made < BUDGET[b] && !tc_json_done(&j)) {
                ok = tc_lm_forward(&m, &c, &id, 1, lg, 1, &S, NULL, NULL, NULL) == TC_LM_OK;
                (void)tc_json_mask(&j, &t, BUDGET[b] - made, mask);
                id = ok ? tc_sample(&s, lg, m.n_vocab, mask, &S) : -1;
                size_t n = 0;
                const char *p = tc_tok_bytes(&t, id, &n);
                ok = p != NULL && len + n <= sizeof out && tc_json_feed(&j, p, n);
                if (ok) { memcpy(out + len, p, n); len += n; made++; }
            }
            /* judged on the text, by a fresh acceptor */
            tc_json_t check;
            tc_json_init(&check, -1);
            complete += ok && tc_json_feed(&check, out, len) && tc_json_done(&check);
            at_limit += made == BUDGET[b];
            runs++;
            if (seed == 3 && b == 4) snprintf(sample, sizeof sample, "%.*s", (int)len, out);
        }
    CHECK_EQ_U(complete, runs);
    CHECK(at_limit > runs / 4);             /* the budget rule was what ended them */
    printf("   %d runs of a random-weight model, budgets 2 to 100 tokens: %d complete objects,\n"
           "     %d of them ended by the budget; one is %s\n", runs, complete, at_limit, sample);
    tc_lm_free(&m);
}

static void section_real(void)
{
    const char *path = getenv("TC_REAL_GGUF");
    if (path == NULL || *path == '\0') {
        printf("   \033[33mSKIP\033[0m real vocabulary: set TC_REAL_GGUF to a Llama-3 GGUF to run it\n");
        return;
    }
    gguf_t g;
    tc_tokenizer_t t;
    const bool ok = gguf_open(&g, path, &A) && tc_tok_load(&t, &g, &A);
    CHECK(ok);
    if (!ok) return;
    section_mask(&t);
    uint8_t *mask = arena_alloc_or_die(&A, (size_t)t.n_vocab, 1);
    tc_json_t j;
    tc_json_init(&j, 1);
    CHECK(tc_json_feed(&j, "{\"a", 3));
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    int count = 0;
    for (int i = 0; i < 20; i++) count = tc_json_mask(&j, &t, INT_MAX, mask);
    clock_gettime(CLOCK_MONOTONIC, &b);
    printf("   real vocabulary: %d of %d tokens may continue a string; %.1f ms a mask"
           " (orientation only)\n", count, (int)t.n_vocab,
           ((double)(b.tv_sec - a.tv_sec) * 1e3 + (double)(b.tv_nsec - a.tv_nsec) * 1e-6) / 20);
    gguf_close(&g);
}

int main(void)
{
    A = arena_create(256ull << 20, "tables");
    S = arena_create(16ull << 20, "scratch");
    CHECK(arena_ok(&A) && arena_ok(&S));
    section_acceptor();
    section_limits();
    section_generation();
    section_real();
    arena_destroy(&A);
    arena_destroy(&S);
    TT_DONE();
}
