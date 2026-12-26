/* tc-generate — a prompt in, text out: tokenize, prefill, decode.
 *
 *   tc-generate model.gguf "a prompt" [--tokens=N] [--ctx=N] [--batch=N]
 *               [--threads=N] [--bos|--no-bos] [--special]
 *               [--temp=T [--top-p=P] [--seed=N]] [--json]
 *
 * The text goes to stdout and everything about it to stderr, so the output can
 * be piped. The two phases are timed apart because they are limited by
 * different things: prefill runs many tokens per weight read and is bound by
 * compute; decode reads every weight for one token and is bound by memory.
 *
 * --json holds the output to one JSON object (json_mask.h). The object is
 * always complete, within --tokens: near the limit, only tokens that still
 * leave room to close it are allowed.
 *
 * A run ends at the token limit, when the context is full, or when the model
 * produces a token that ends generation. A file can have several of those, and
 * which ones this run will stop at, each with the reason, is printed before the
 * first token is generated (tokenizer.h has the rule). The end token itself is
 * not written; the last line names it.
 *
 * stdout is text. A control token the model produces is not text, so its
 * spelling is not written there, where it could not be told from the same
 * characters as text; the summary says how many were left out and which came
 * first. User-defined tokens are text and are written.
 *
 * The prompt is used as given. No chat template is applied: that belongs to the
 * caller. Control tokens spelled in the prompt are text unless --special is
 * given; user-defined tokens are read either way, because that is what the file
 * says they are for. When the file does not say whether a BOS token belongs in
 * front, the caller has to: a wrong guess changes every answer and announces
 * nothing.
 */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "arena.h"
#include "json_mask.h"
#include "lm.h"
#include "pool.h"
#include "sampler.h"
#include "tokenizer.h"

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static size_t peak_rss_bytes(void)
{
    struct rusage u;
    if (getrusage(RUSAGE_SELF, &u) != 0) return 0;
#ifdef __APPLE__
    return (size_t)u.ru_maxrss;             /* bytes here, KiB on Linux */
#else
    return (size_t)u.ru_maxrss * 1024u;
#endif
}

static int die(const char *what, const char *why)
{
    fprintf(stderr, "tc-generate: %s: %s\n", what, why);
    return 1;
}

/* "444 '<|end_of_text|>'" */
static const char *token_name(const tc_tokenizer_t *t, int32_t id, char *buf, size_t cap)
{
    size_t n;
    const char *b = tc_tok_bytes(t, id, &n);
    snprintf(buf, cap, "%d '%.*s'", (int)id, (int)(n < 64 ? n : 64), b != NULL ? b : "");
    return buf;
}

/* Which tokens end this run, and why each: said before anything is generated,
 * so that no output depends on a rule the reader was not shown. */
static void print_stop_set(const tc_tokenizer_t *t)
{
    char nm[96], why[128];          /* the four reasons together are 102 characters */
    int32_t control = 0;
    for (int32_t id = 0; id < t->n_vocab; id++) control += t->type[id] == TC_TOK_CONTROL;
    if (t->n_stop == 0) {
        fprintf(stderr, "  stops at no token: the file names no end token in a key and has none of the\n"
                "           Llama-3 names. Only --tokens or a full context ends this run\n");
        return;
    }
    for (int32_t i = 0; i < t->n_stop; i++)
        fprintf(stderr, "  %s %-28s %s\n", i == 0 ? "stops at" : "        ",
                token_name(t, t->stop[i].id, nm, sizeof nm),
                tc_tok_stop_str(t->stop[i].why, why, sizeof why));
    const int other = (int)(control - t->n_stop);
    fprintf(stderr, "           %d other control token%s of the file do%s not end a run\n",
            other, other == 1 ? "" : "s", other == 1 ? "es" : "");
}

/* --name=N with N in lo .. hi. True when the argument is this option. */
static bool int_opt(const char *arg, const char *name, long lo, long hi, int *out, bool *bad)
{
    const size_t n = strlen(name);
    if (strncmp(arg, name, n) != 0) return false;
    char *end;
    errno = 0;
    const long v = strtol(arg + n, &end, 10);
    if (end == arg + n || *end != '\0' || errno != 0 || v < lo || v > hi) *bad = true;
    else *out = (int)v;
    return true;
}

static bool float_opt(const char *arg, const char *name, float *out, bool *bad)
{
    const size_t n = strlen(name);
    if (strncmp(arg, name, n) != 0) return false;
    char *end;
    *out = strtof(arg + n, &end);           /* the range is the sampler's to check */
    if (end == arg + n || *end != '\0') *bad = true;
    return true;
}

static void usage(void)
{
    fprintf(stderr,
            "usage: tc-generate MODEL.gguf PROMPT [options]\n"
            "  --tokens=N       generate at most N tokens (default 128)\n"
            "  --ctx=N          context length (default: what the prompt and N need)\n"
            "  --batch=N        prompt tokens per forward (default 256)\n"
            "  --threads=N      default: every CPU\n"
            "  --bos, --no-bos  begin with the BOS token or not; needed when the file\n"
            "                   does not say\n"
            "  --temp=T         sampling temperature (default 0: greedy)\n"
            "  --top-p=P        keep the most likely tokens up to mass P (default 1)\n"
            "  --seed=N         of the random stream (default 0)\n"
            "  --json           write exactly one JSON object\n"
            "  --special        read control tokens such as <|eot_id|> in PROMPT\n");
}

int main(int argc, char **argv)
{
    const char *path = NULL, *prompt = NULL;
    int n_gen = 128, n_ctx = 0, batch = 256, threads = tc_pool_default_threads(), bos = -1, seed = 0;
    float temp = 0.0f, top_p = 1.0f;
    bool special = false, json = false;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        bool bad = false;
        if (strncmp(a, "--", 2) != 0) {
            if (path == NULL) path = a;
            else if (prompt == NULL) prompt = a;
            else bad = true;
        }
        else if (int_opt(a, "--tokens=", 0, 1 << 24, &n_gen, &bad)) {}
        else if (int_opt(a, "--ctx=", 1, 1 << 24, &n_ctx, &bad)) {}
        else if (int_opt(a, "--batch=", 1, 1 << 16, &batch, &bad)) {}
        else if (int_opt(a, "--threads=", 1, 256, &threads, &bad)) {}
        else if (int_opt(a, "--seed=", 0, INT32_MAX, &seed, &bad)) {}
        else if (float_opt(a, "--temp=", &temp, &bad)) {}
        else if (float_opt(a, "--top-p=", &top_p, &bad)) {}
        else if (strcmp(a, "--bos") == 0) bos = 1;
        else if (strcmp(a, "--no-bos") == 0) bos = 0;
        else if (strcmp(a, "--special") == 0) special = true;
        else if (strcmp(a, "--json") == 0) json = true;
        else bad = true;
        if (bad) { fprintf(stderr, "tc-generate: bad argument '%s'\n", a); usage(); return 2; }
    }
    if (path == NULL || prompt == NULL) { usage(); return 2; }

    tc_sampler_t smp;
    if (!tc_sampler_init(&smp, temp, top_p, (uint64_t)seed))
        return die("sampling", "--temp must be 0 or more, --top-p in (0, 1]");

    if (json && n_gen < 2) return die("--json", "an object needs --tokens=2 or more");

    arena_t meta = arena_create(1ull << 30, "model");
    arena_t work = arena_create(1ull << 30, "prompt");
    if (!arena_ok(&meta) || !arena_ok(&work)) return die("memory", "cannot reserve arenas");

    tc_lm_t m;
    tc_tokenizer_t t;
    if (!tc_lm_load(&m, path, &meta)) return die(path, m.err);
    if (!tc_tok_load(&t, &m.gguf, &meta)) return die(path, t.err);
    if (t.n_vocab != m.n_vocab) return die(path, "tokenizer and model differ in vocabulary size");

    if (bos < 0) bos = t.add_bos;
    if (bos < 0) return die(path, "the file does not say whether to add BOS: give --bos or --no-bos");
    if (bos == 1 && t.bos < 0) return die(path, "the file names no BOS token");
    print_stop_set(&t);

    /* ---- prompt */
    const size_t len = strlen(prompt);
    int32_t *ids = arena_alloc(&work, (len + 1) * sizeof *ids, _Alignof(int32_t));
    size_t n_text = 0;
    if (ids == NULL) return die("prompt", "too long");
    if (bos == 1) ids[0] = t.bos;
    const tc_tok_status_t ts = tc_tok_encode(&t, prompt, len, special, ids + bos, len, &n_text, &work);
    if (ts != TC_TOK_OK) return die("prompt", tc_tok_status_str(ts));
    const size_t n_all = n_text + (size_t)bos;
    if (n_all == 0) return die("prompt", "no tokens: an empty prompt needs --bos");
    if (n_all > (size_t)m.n_ctx_train) return die("prompt", "longer than the model's context");
    const int n_prompt = (int)n_all;

    /* The last token generated is never fed back, hence the - 1. */
    if (n_ctx == 0) {
        const long want = (long)n_prompt + (n_gen > 0 ? n_gen - 1 : 0);
        n_ctx = want < m.n_ctx_train ? (int)want : m.n_ctx_train;
    }
    if (n_ctx > m.n_ctx_train) return die("--ctx", "longer than the model's context");
    if (n_prompt > n_ctx) return die("prompt", "longer than --ctx");
    if (batch > n_prompt) batch = n_prompt;
    /* The budget the mask counts down must be one the context can hold. */
    if (json && n_gen > n_ctx - n_prompt + 1) n_gen = n_ctx - n_prompt + 1;
    if (json && n_gen < 2) return die("--json", "no room for an object in the context");

    const size_t per_token = tc_lm_cache_bytes_per_token(&m);
    const size_t need_s = tc_lm_scratch_bytes(&m, batch, n_ctx, threads);
    arena_t kv      = arena_create(per_token * (size_t)n_ctx + 4 * ARENA_DEFAULT_ALIGN, "kv cache");
    arena_t scratch = arena_create(need_s, "activations");
    float *logits = arena_alloc(&work, (size_t)m.n_vocab * sizeof(float), ARENA_DEFAULT_ALIGN);
    tc_lm_cache_t c;
    if (!arena_ok(&kv) || !arena_ok(&scratch) || logits == NULL || !tc_lm_cache_init(&c, &m, n_ctx, &kv))
        return die("memory", "cannot reserve the cache and activations");
    tc_pool_t *pool = tc_pool_create(threads);
    if (pool == NULL) return die("threads", "cannot create the pool");

    /* ---- prefill, then one token per forward */
    double t_pre = now_s();
    tc_lm_status_t st = tc_lm_prefill(&m, &c, ids, n_prompt, batch, logits, &scratch, pool);
    t_pre = now_s() - t_pre;
    if (st != TC_LM_OK) return die("prefill", tc_lm_status_str(st));

    uint8_t *mask = NULL;
    tc_json_t js;
    tc_json_init(&js, 1);
    if (json && (mask = arena_alloc(&work, (size_t)m.n_vocab, 1)) == NULL)
        return die("memory", "cannot reserve the mask");

    int made = 0, forwards = 0, unwritten = 0, first_unwritten = 0;
    int32_t first_unwritten_id = -1;
    char stop_buf[160];
    const char *stop = "token limit";
    double t_dec = 0.0;
    while (made < n_gen) {
        if (json) (void)tc_json_mask(&js, &t, n_gen - made, mask);
        const int32_t id = tc_sample(&smp, logits, m.n_vocab, mask, &work);
        if (id < 0) return die("sampling", "no usable logit: the forward gave NaN or infinity");
        if (tc_tok_stop_why(&t, id) != 0) {
            char nm[96];
            snprintf(stop_buf, sizeof stop_buf, "end-of-generation token %s",
                     token_name(&t, id, nm, sizeof nm));
            stop = stop_buf;
            break;
        }
        size_t n;
        const char *b = tc_tok_bytes(&t, id, &n);
        made++;
        if (t.type[id] == TC_TOK_CONTROL) {     /* not text: counted, not written */
            if (unwritten++ == 0) { first_unwritten = made; first_unwritten_id = id; }
        } else {
            fwrite(b, 1, n, stdout);
            fflush(stdout);
        }
        if (json && tc_json_feed(&js, b, n) && tc_json_done(&js)) { stop = "object complete"; break; }
        if (made == n_gen) break;
        if (c.n_past == c.n_ctx) { stop = "context full"; break; }
        const double t0 = now_s();
        st = tc_lm_forward(&m, &c, &id, 1, logits, 1, &scratch, pool, NULL, NULL);
        t_dec += now_s() - t0;
        if (st != TC_LM_OK) return die("decode", tc_lm_status_str(st));
        forwards++;
    }
    printf("\n");

    char b1[32], b2[32], b3[32];
    fprintf(stderr, "\n  prefill  %d tokens in %.3f s = %.1f tok/s  (batches of %d, %d threads)\n",
            n_prompt, t_pre, n_prompt / t_pre, batch, threads);
    if (forwards > 0)
        fprintf(stderr, "  decode   %d forwards in %.3f s = %.1f tok/s\n",
                forwards, t_dec, forwards / t_dec);
    if (temp > 0.0f)
        fprintf(stderr, "  sampling temperature %g, top-p %g, seed %d\n",
                (double)temp, (double)top_p, seed);
    fprintf(stderr, "  stopped after %d tokens: %s\n", made, stop);
    if (unwritten > 0) {
        char nm[96];
        fprintf(stderr, "  not written: %d control token%s among them, the first at token %d: %s\n",
                unwritten, unwritten == 1 ? "" : "s", first_unwritten,
                token_name(&t, first_unwritten_id, nm, sizeof nm));
    }
    fprintf(stderr, "  context  %d of %d (model limit %d); KV cache %zu bytes a token, %s in all\n",
            c.n_past, n_ctx, m.n_ctx_train, per_token,
            arena_fmt_bytes(b1, sizeof b1, per_token * (size_t)n_ctx));
    fprintf(stderr, "  memory   activations %s, peak resident %s (weights are mapped, and count"
            " only while resident); file %s\n",
            arena_fmt_bytes(b2, sizeof b2, arena_peak(&scratch)),
            arena_fmt_bytes(b3, sizeof b3, peak_rss_bytes()),
            arena_fmt_bytes(b1, sizeof b1, m.gguf.map_size));

    tc_pool_destroy(pool);
    tc_lm_free(&m);
    arena_destroy(&scratch);
    arena_destroy(&kv);
    arena_destroy(&work);
    arena_destroy(&meta);
    return 0;
}
