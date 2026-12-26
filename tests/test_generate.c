/* Gate for tc-generate as a program: the tool is run, and what it wrote is read.
 *
 * The fixture model has random weights, so what it writes means nothing. What
 * is checked is where a run ends, what it says about that, and which bytes
 * reach stdout.
 *
 * The file has two tokens that end generation, <|end_of_text|> (444) and
 * <|eot_id|> (445), and only the second is named in a key. Until 2026-12-25
 * the tool stopped at the key's token alone: for the prompt "ryn" it wrote
 * "<|end_of_text|>" as text and went on to the token limit.
 *
 * The expected tokens are not this engine's word alone. For each prompt below
 * a llama.cpp server build, given the same file and the same prompt tokens,
 * generated the same tokens greedily and stopped at the same end token
 * (MEASURED on 2026-12-25 in a working session, fp32 path; the harness is not
 * in this repository). The prompts were picked so that the smallest gap between
 * the first and the second choice of any step is 0.35 logits or more, and 0.04
 * for "ryn": the two engines differ by 4e-5, and two builds of this one by
 * less.
 */
#include "tt.h"
#include "arena.h"
#include "json_mask.h"
#include "lm.h"
#include "sampler.h"
#include "tokenizer.h"

#include <sys/wait.h>
#include <unistd.h>

#define FX_LM "tests/fixtures/lm.gguf"

static char DIR[900], TOOL[1024];   /* where this test was built, and the tool there */

typedef struct {
    bool   ran;                     /* started, and exited with status 0      */
    size_t n_out;
    char   out[4096], err[8192];    /* both NUL-terminated                    */
} run_t;

/* stdout comes through the pipe and stderr through a file in the build tree,
 * removed again. The prompt goes inside single quotes, so it must not hold one. */
static void run(run_t *r, const char *prompt, const char *opts)
{
    memset(r, 0, sizeof *r);
    char path[1024], cmd[4096];
    snprintf(path, sizeof path, "%s/test_generate_stderr_XXXXXX", DIR);
    const int fd = mkstemp(path);
    if (fd < 0) return;
    close(fd);
    snprintf(cmd, sizeof cmd, "'%s' '%s' '%s' %s 2>'%s'", TOOL, FX_LM, prompt, opts, path);
    FILE *p = popen(cmd, "r");
    if (p != NULL) {
        r->n_out = fread(r->out, 1, sizeof r->out - 1, p);
        const int status = pclose(p);
        r->ran = WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
    FILE *e = fopen(path, "rb");
    if (e != NULL) {
        const size_t n = fread(r->err, 1, sizeof r->err - 1, e);
        r->err[n] = '\0';
        fclose(e);
    }
    unlink(path);
}

/* One run: the bytes on stdout (the tool adds a newline), the line that says
 * why it ended, and optionally one more piece of stderr. */
static void expect(const char *prompt, const char *opts, const char *out, size_t n_out,
                   const char *stopped, const char *also)
{
    run_t r;
    run(&r, prompt, opts);
    CHECK(r.ran);
    const bool bytes = r.n_out == n_out + 1 && memcmp(r.out, out, n_out) == 0 && r.out[n_out] == '\n';
    CHECK(bytes);
    const bool why = strstr(r.err, stopped) != NULL && (also == NULL || strstr(r.err, also) != NULL);
    CHECK(why);
    if (!r.ran || !bytes || !why)
        fprintf(stderr, "  \"%s\" %s: %zu bytes on stdout, expected %zu; stderr was\n%s\n",
                prompt, opts, r.n_out, n_out + 1, r.err);
}

#define EXPECT(prompt, opts, out, stopped, also) \
    expect(prompt, opts, out, sizeof out - 1, "  stopped after " stopped "\n", also)

static void section_stop(void)
{
    /* the first token is an end token that no key names; nothing is written */
    EXPECT("ryn", "--no-bos --tokens=6", "",
           "0 tokens: end-of-generation token 444 '<|end_of_text|>'", NULL);
    /* the same end token after four tokens, whose bytes are not UTF-8 */
    EXPECT("xio", "--no-bos --tokens=12", "\xBF is\x87 weight",
           "4 tokens: end-of-generation token 444 '<|end_of_text|>'", NULL);
    /* the end token the key names */
    EXPECT("depth current strong", "--no-bos --tokens=12", " wor (",
           "2 tokens: end-of-generation token 445 '<|eot_id|>'", NULL);
    /* a user-defined token on the way is text, and is written */
    EXPECT("memory light ] strong", "--no-bos --tokens=12", "\x14<mark>+et then",
           "4 tokens: end-of-generation token 445 '<|eot_id|>'", NULL);
    /* the limit still ends a run, and counts as before */
    EXPECT("we wall", "--no-bos --tokens=5", "\xD8lear'm\x1E\xAF", "5 tokens: token limit", NULL);
    EXPECT("we wall", "--no-bos --tokens=0", "", "0 tokens: token limit", NULL);
    /* a control token that ends nothing: counted, reported, and not written */
    EXPECT("sure is ryn null", "--no-bos --tokens=6", "++)fish102 li read", "6 tokens: token limit",
           "  not written: 1 control token among them, the first at token 6: 443 '<|begin_of_text|>'\n");

    /* The set is printed with each reason, before the run and not after it. */
    run_t r;
    run(&r, "ryn", "--no-bos --tokens=6");
    const char *set = strstr(r.err, "  stops at 444 '<|end_of_text|>'"),
               *second = strstr(r.err, " 445 '<|eot_id|>'"),
               *rest = strstr(r.err, "1 other control token of the file does not end a run"),
               *prefill = strstr(r.err, "  prefill ");
    CHECK(set != NULL && second != NULL && rest != NULL && prefill != NULL);
    if (set != NULL && second != NULL && rest != NULL && prefill != NULL) {
        CHECK(set < second && second < rest && rest < prefill);
        const char *eol = strchr(set, '\n');
        CHECK(eol != NULL && eol - set > 27 && memcmp(eol - 27, "a Llama-3 end token by name", 27) == 0);
        CHECK(strstr(second, "the file's eos_token_id; a Llama-3 end token by name\n") != NULL);
        CHECK(strstr(set, "eos_token_id") > second);    /* 444 is not there by a key */
    }
    printf("   7 runs of the tool end where the other engine's did: at either end token, or at\n"
           "   the limit; a control token is not written, a user-defined one is\n");
}

/* --json: the mask forbids every special token while the object is open, so no
 * end token can cut it short, and the run ends when the object does. */
static void section_json(void)
{
    static const int TOKENS[] = { 2, 3, 5, 8, 20, 64 };
    int runs = 0, complete = 0;
    for (int seed = 0; seed < 6; seed++)
        for (size_t k = 0; k < sizeof TOKENS / sizeof TOKENS[0]; k++) {
            char opts[128];
            snprintf(opts, sizeof opts, "--bos --json --tokens=%d --temp=%s --seed=%d", TOKENS[k],
                     seed == 0 ? "0" : "1.2", seed);
            run_t r;
            run(&r, "The reef as JSON:", opts);
            tc_json_t j;
            tc_json_init(&j, -1);
            const bool object = r.ran && r.n_out >= 3 && r.out[r.n_out - 1] == '\n'
                                && tc_json_feed(&j, r.out, r.n_out - 1) && tc_json_done(&j);
            int made = -1;
            const char *s = strstr(r.err, "  stopped after ");
            const bool said = s != NULL && sscanf(s, "  stopped after %d tokens: object complete", &made) == 1
                              && strstr(s, " tokens: object complete\n") != NULL
                              && made >= 2 && made <= TOKENS[k];
            CHECK(object);
            CHECK(said);
            if (!object || !said) fprintf(stderr, "  %s: stdout %zu bytes; stderr was\n%s\n", opts, r.n_out, r.err);
            runs++;
            complete += object && said;
        }
    printf("   --json: %d of %d runs of the tool wrote one complete object within the limit\n",
           complete, runs);
}

/* The same fact without the tool: after "ryn" the model's first choice is
 * <|end_of_text|>, which is in the stop set by its name and by no key. */
static void section_model(void)
{
    arena_t a = arena_create(64ull << 20, "model"), s = arena_create(64ull << 20, "scratch");
    tc_lm_t m;
    tc_tokenizer_t t;
    if (!arena_ok(&a) || !arena_ok(&s) || !tc_lm_load(&m, FX_LM, &a) || !tc_tok_load(&t, &m.gguf, &a)) {
        CHECK(false);
        return;
    }
    CHECK(t.n_stop == 2 && t.stop[0].id == 444 && t.stop[0].why == TC_STOP_NAME
          && t.stop[1].id == 445 && t.stop[1].why == (TC_STOP_EOS | TC_STOP_NAME));
    int32_t ids[8];
    size_t n = 0;
    CHECK(tc_tok_encode(&t, "ryn", 3, false, ids, 8, &n, &s) == TC_TOK_OK && n == 3);
    tc_lm_cache_t c;
    float *lg = arena_alloc_or_die(&a, (size_t)m.n_vocab * sizeof *lg, 64);
    tc_sampler_t smp;
    CHECK(tc_lm_cache_init(&c, &m, 8, &a) && tc_sampler_init(&smp, 0.0f, 1.0f, 0));
    CHECK(tc_lm_prefill(&m, &c, ids, (int)n, 8, lg, &s, NULL) == TC_LM_OK);
    const int32_t first = tc_sample(&smp, lg, m.n_vocab, NULL, &s);
    CHECK(first == 444 && tc_tok_stop_why(&t, first) == TC_STOP_NAME && first != t.eos);
    float second = -1e30f;
    for (int32_t id = 0; id < m.n_vocab; id++)
        if (id != first && lg[id] > second) second = lg[id];
    CHECK(first >= 0 && lg[first] - second > 0.03f);    /* 0.040 measured */
    tc_lm_free(&m);
    arena_destroy(&a);
    arena_destroy(&s);
}

int main(int argc, char **argv)
{
    /* The tool is the one built next to this test. */
    const char *slash = argc > 0 ? strrchr(argv[0], '/') : NULL;
    snprintf(DIR, sizeof DIR, "%.*s", slash != NULL ? (int)(slash - argv[0]) : 1,
             slash != NULL ? argv[0] : ".");
    snprintf(TOOL, sizeof TOOL, "%s/tc-generate", DIR);
    const bool there = access(TOOL, X_OK) == 0 && strchr(TOOL, '\'') == NULL;
    CHECK(there);
    if (!there) {
        fprintf(stderr, "  %s is not there: `make` builds it before this test\n", TOOL);
        TT_DONE();
    }
    section_model();
    section_stop();
    section_json();
    TT_DONE();
}
