/* Gate for the byte-level BPE tokenizer (src/tokenizer.c).
 *
 * The gate is equality: a token id is right or it is wrong. Expected splits and
 * ids come from tools/gen_lm_fixtures.py, which runs the published pattern on
 * the `regex` package and the merges on open_clip's own BPE loop, so neither
 * stage is compared with a second copy of this C code. What that does not
 * cover: no reference Llama tokenizer was available offline, so agreement with
 * one is not claimed here.
 *
 * tokenizer.gguf also holds the pattern's character classes as of Unicode
 * 15.0.0, the version this tokenizer is defined by: the classes of the `regex`
 * package, taken from it one code point at a time, less what 15.0.0 had not
 * assigned. The splitter is held to them on every code point, which is the
 * gate on src/unicode_tables.h. That table is made from the same package, but
 * it learns what 15.0.0 had assigned from a list, and the fixture from
 * Python's character database; this is where a fault in either, a table from
 * another Unicode version, or another idea of whitespace would show. The
 * version itself is written three times, in the table, in the fixture and
 * here, and the three must agree.
 *
 * Special tokens. Which tokens are recognised in text, and in what order when
 * two of them overlap, is the rule llama.cpp publishes; the fixture's expected
 * ids are that rule written as a list of fragments in the generator, which is
 * not how the C code does it. Five texts carry ids that another engine gave
 * (SERVER below). The fixture also holds a second vocabulary, the first with
 * three tokens respelled so that special tokens overlap, as a list of edits
 * that are applied here to the parsed file in memory.
 *
 * tokenizer.gguf holds a 448-token vocabulary trained for the purpose, and runs
 * everywhere. tokenizer_real.gguf holds texts and expected ids for the real
 * Llama-3 vocabulary and needs the model file that has it:
 *
 *   TC_REAL_GGUF=/path/to/llama-3.gguf ./build/test_tokenizer
 */
#include "tt.h"
#include "arena.h"
#include "gguf.h"
#include "tokenizer.h"

#include <stdint.h>

#define FX_TINY "tests/fixtures/tokenizer.gguf"
#define FX_REAL "tests/fixtures/tokenizer_real.gguf"

static arena_t A, S;                        /* tables; scratch */

static uint32_t rng_state = 1;
static uint32_t rnd(void)
{
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return rng_state;
}

/* ---- fixture access: a list of rows, flat with offsets */

typedef struct { const int32_t *off, *val; size_t rows; } rows_t;

static const gguf_tensor_t *tensor(const gguf_t *g, const char *name, ggml_type_t type)
{
    const gguf_tensor_t *t = gguf_tensor(g, name);
    if (t == NULL || t->type != type) {
        fprintf(stderr, "  missing fixture '%s'\n", name);
        exit(1);
    }
    return t;
}

static rows_t rows(const gguf_t *g, const char *name)
{
    char off[64];
    snprintf(off, sizeof off, "%s_off", name);
    const gguf_tensor_t *o = tensor(g, off, GGML_TYPE_I32);
    return (rows_t){ o->data, tensor(g, name, GGML_TYPE_I32)->data, (size_t)o->n_elem - 1 };
}

typedef struct { const char *bytes; const int32_t *off; size_t n; } texts_t;

static texts_t texts(const gguf_t *g, const char *prefix)
{
    char nm[64];
    snprintf(nm, sizeof nm, "%s.text", prefix);
    const char *b = tensor(g, nm, GGML_TYPE_I8)->data;
    snprintf(nm, sizeof nm, "%s.text_off", prefix);
    const gguf_tensor_t *o = tensor(g, nm, GGML_TYPE_I32);
    return (texts_t){ b, o->data, (size_t)o->n_elem - 1 };
}

/* ---- the checks every text gets */

/* ids equal to the expected row, and the ids' bytes equal to the text. */
static bool encode_matches(const tc_tokenizer_t *t, const char *s, size_t n, bool special,
                           rows_t want, size_t row)
{
    int32_t *ids = malloc((n + 1) * sizeof *ids);
    size_t k = 0;
    if (ids == NULL) exit(1);
    const tc_tok_status_t st = tc_tok_encode(t, s, n, special, ids, n, &k, &S);
    const size_t wn = (size_t)(want.off[row + 1] - want.off[row]);
    bool ok = st == TC_TOK_OK && k == wn &&
              (wn == 0 || memcmp(ids, want.val + want.off[row], wn * sizeof *ids) == 0);

    size_t at = 0;
    for (size_t i = 0; ok && i < k; i++) {
        size_t len;
        const char *b = tc_tok_bytes(t, ids[i], &len);
        ok = b != NULL && at + len <= n && memcmp(s + at, b, len) == 0;
        at += len;
    }
    ok = ok && at == n;
    if (!ok) {
        fprintf(stderr, "  text %zu (%zu bytes): %s, %zu ids, expected %zu\n   got ",
                row, n, tc_tok_status_str(st), k, wn);
        for (size_t i = 0; i < k && i < 24; i++) fprintf(stderr, " %d", (int)ids[i]);
        fprintf(stderr, "\n   want");
        for (size_t i = 0; i < wn && i < 24; i++)
            fprintf(stderr, " %d", (int)want.val[want.off[row] + (int32_t)i]);
        fprintf(stderr, "\n");
    }
    free(ids);
    return ok;
}

/* The heap in tc_tok_encode against the definition, on one piece. Skips a
 * piece that is a whole token, which never reaches the merges. */
static int heap_matches_ref(const tc_tokenizer_t *t, const char *s, size_t n)
{
    int32_t *a = malloc(n * sizeof *a), *b = malloc(n * sizeof *b);
    size_t k = 0;
    if (a == NULL || b == NULL) exit(1);
    int r = 0;
    if (tc_tok_encode(t, s, n, false, a, n, &k, &S) != TC_TOK_OK) r = -1;
    else if (k > 1) {
        const size_t kr = tc_ref_bpe(t, s, n, b);
        r = kr == k && memcmp(a, b, k * sizeof *a) == 0 ? 1 : -1;
    }
    free(a); free(b);
    return r;
}

static size_t special_texts(const tc_tokenizer_t *t, const gguf_t *fx, const char *prefix);

/* ---- sections */

static void section_fixture(const tc_tokenizer_t *t, const gguf_t *fx)
{
    const texts_t tx = texts(fx, "plain");
    const rows_t ids = rows(fx, "plain.ids"), pcs = rows(fx, "plain.pieces");
    CHECK_EQ_U(ids.rows, tx.n);
    CHECK_EQ_U(pcs.rows, tx.n);
    size_t n_pieces = 0, n_merged = 0;
    for (size_t i = 0; i < tx.n; i++) {
        const char *s = tx.bytes + tx.off[i];
        const size_t n = (size_t)(tx.off[i + 1] - tx.off[i]);

        bool split_ok = true;
        size_t at = 0;
        int32_t p = pcs.off[i];
        while (at < n && split_ok) {
            const size_t l = tc_tok_next_piece(s + at, n - at);
            split_ok = p < pcs.off[i + 1] && l == (size_t)pcs.val[p];
            if (split_ok) {
                const int r = heap_matches_ref(t, s + at, l);
                CHECK(r >= 0);
                n_merged += r > 0;
            }
            at += l; p++; n_pieces++;
        }
        split_ok = split_ok && p == pcs.off[i + 1];
        CHECK(split_ok);
        if (!split_ok) fprintf(stderr, "  text %zu splits differently near byte %zu\n", i, at);
        CHECK(encode_matches(t, s, n, false, ids, i));
    }
    printf("   %zu texts, %zu pieces (%zu through the merges): splits, ids and round trip exact\n",
           tx.n, n_pieces, n_merged);

    const size_t differ = special_texts(t, fx, "special");
    printf("   %zu texts with special tokens: ids exact when control tokens are asked for and\n"
           "   when they are not (%zu texts read differently)\n", texts(fx, "special").n, differ);
}

/* Both encodings of every text of one set. Returns how many texts the fixture
 * encodes differently in the two. */
static size_t special_texts(const tc_tokenizer_t *t, const gguf_t *fx, const char *prefix)
{
    char a[64], b[64];
    snprintf(a, sizeof a, "%s.ids", prefix);
    snprintf(b, sizeof b, "%s.ids_plain", prefix);
    const texts_t sp = texts(fx, prefix);
    const rows_t with = rows(fx, a), without = rows(fx, b);
    CHECK_EQ_U(with.rows, sp.n);
    CHECK_EQ_U(without.rows, sp.n);
    size_t differ = 0;
    for (size_t i = 0; i < sp.n; i++) {
        const char *s = sp.bytes + sp.off[i];
        const size_t n = (size_t)(sp.off[i + 1] - sp.off[i]);
        CHECK(encode_matches(t, s, n, true, with, i));
        CHECK(encode_matches(t, s, n, false, without, i));
        const int32_t wn = with.off[i + 1] - with.off[i], pn = without.off[i + 1] - without.off[i];
        differ += wn != pn || memcmp(with.val + with.off[i], without.val + without.off[i],
                                     (size_t)wn * sizeof(int32_t)) != 0;
    }
    return differ;
}

/* What a llama.cpp server build answered for five texts on this vocabulary,
 * asked for plain text (parse_special off). MEASURED on 2026-12-25 in a working
 * session; the harness is not in this repository. These ids come from no code
 * here: <mark> (446) and <mark>+ (447) are user-defined tokens, and that engine
 * finds them without being asked. */
static void section_server(const tc_tokenizer_t *t)
{
    static const struct { const char *s; size_t n; int32_t ids[6]; } SERVER[] = {
        { "<mark>", 1, { 446 } },
        { "<mark>+", 1, { 447 } },
        { "<mark>+<mark> +<mark>++", 5, { 447, 446, 418, 447, 10 } },
        { "  <mark>  x", 5, { 220, 220, 446, 220, 385 } },
        { "x<mark>y", 3, { 87, 446, 88 } },
    };
    for (size_t i = 0; i < sizeof SERVER / sizeof SERVER[0]; i++) {
        int32_t ids[32];
        size_t n = 0;
        const bool ok = tc_tok_encode(t, SERVER[i].s, strlen(SERVER[i].s), false, ids, 32, &n, &S)
                        == TC_TOK_OK && n == SERVER[i].n
                        && memcmp(ids, SERVER[i].ids, n * sizeof *ids) == 0;
        CHECK(ok);
        if (!ok) fprintf(stderr, "  \"%s\": %zu ids, the other engine gave %zu\n",
                         SERVER[i].s, n, SERVER[i].n);
    }
}

/* The second vocabulary: the fixture's own, with the tokens of variant.edit_id
 * respelled and retyped so that special tokens overlap. Which one gets the
 * text then is the order of the rule: the longest spelling first over the whole
 * text, the lower id among equal lengths. */
static void section_variant(gguf_t *g)
{
    gguf_arr_t *tok = &((gguf_kv_t *)gguf_find(g, "tokenizer.ggml.tokens"))->v.arr,
               *typ = &((gguf_kv_t *)gguf_find(g, "tokenizer.ggml.token_type"))->v.arr;
    const texts_t name = texts(g, "variant.edit");
    const gguf_tensor_t *at = tensor(g, "variant.edit_id", GGML_TYPE_I32),
                        *ty = tensor(g, "variant.edit_type", GGML_TYPE_I32);
    CHECK(name.n > 0 && at->n_elem == name.n && ty->n_elem == name.n);
    gguf_str_t *strs = malloc((size_t)tok->len * sizeof *strs);
    int32_t *types = malloc((size_t)typ->len * sizeof *types);
    if (strs == NULL || types == NULL) exit(1);
    memcpy(strs, tok->strs, (size_t)tok->len * sizeof *strs);
    memcpy(types, typ->data, (size_t)typ->len * sizeof *types);
    for (size_t i = 0; i < name.n; i++) {
        const int32_t id = ((const int32_t *)at->data)[i];
        if (id < 0 || (uint64_t)id >= tok->len) exit(1);
        strs[id] = (gguf_str_t){ name.bytes + name.off[i], (uint64_t)(name.off[i + 1] - name.off[i]) };
        types[id] = ((const int32_t *)ty->data)[i];
    }
    gguf_str_t *const keep_strs = tok->strs;
    const void *const keep_types = typ->data;
    tok->strs = strs;
    typ->data = types;
    tc_tokenizer_t v;
    const bool loaded = tc_tok_load(&v, g, &A);
    tok->strs = keep_strs;
    typ->data = keep_types;
    CHECK(loaded);
    if (loaded) {
        const size_t differ = special_texts(&v, g, "variant");
        printf("   %zu texts on a vocabulary whose special tokens overlap: ids exact both ways"
               " (%zu read differently)\n", texts(g, "variant").n, differ);
    } else {
        fprintf(stderr, "  variant vocabulary: %s\n", v.err);
    }
    free(strs); free(types);
}

/* Splits worked out by hand from the pattern, '|' between pieces. */
static void section_by_hand(void)
{
    static const char *const CASE[] = {
        "it|'s", "IT|'LL", "''|re", "x|'v", "rock|'n",       /* 'v and 'n are no suffix */
        " a", " | a", "  | a", "\t|\ta", "123|456|7", " |12", "a|1|b",
        " .,!|x", ".\n\n|x", " \n \n| x", " \n \n|  | x", "a|   ", "a|  | b", "\r\n|a",
        "((|a", "\"a|\":", "$a|$|1", "\xC3\xA9t\xC3\xA9", "a|\xCC\x81",     /* e-acute; a combining mark is not \p{L} */
        "\xC2\xA0\x61",                                     /* NBSP leads a word */
        /* U+001C..U+001F are not \s: they join punctuation and end a whitespace run */
        "!\x1C", "\x1C|\t", " | \x1F", "\x1D\n|\x1E", "\x1F|1|\x1F",
        /* U+0870, a letter since Unicode 14. U+10D40, a digit since 16 and so
         * of no class here: it does not continue a number, it leads a word as
         * any one character of no class may, and four of them are one piece */
        "a\xE0\xA1\xB0", "1|\xF0\x90\xB5\x80\xE0\xA1\xB0",
        "\xF0\x90\xB5\x80\xF0\x90\xB5\x80\xF0\x90\xB5\x80\xF0\x90\xB5\x80",
        /* Either side of Unicode 15.0.0. U+323AF, the last letter it assigned,
         * continues a word; U+2EBF0, the first that 15.1 assigned, ends one
         * and leads one. U+1E4F0, a digit of 15.0, continues a number. */
        "a\xF0\xB2\x8E\xAF", "a|\xF0\xAE\xAF\xB0", "\xF0\xAE\xAF\xB0\x61|1",
        "1\xF0\x9E\x93\xB0", "1\xF0\x9E\x93\xB0|\xF0\x90\xB5\x80",
    };
    for (size_t i = 0; i < sizeof CASE / sizeof CASE[0]; i++) {
        char text[64];
        size_t n = 0, cut[16], nc = 0;
        for (const char *p = CASE[i]; *p; p++) {
            if (*p == '|') cut[nc++] = n;
            else text[n++] = *p;
        }
        cut[nc++] = n;
        size_t at = 0, k = 0;
        bool ok = true;
        while (at < n && ok) {
            at += tc_tok_next_piece(text + at, n - at);
            ok = k < nc && cut[k++] == at;
        }
        ok = ok && k == nc;
        CHECK(ok);
        if (!ok) fprintf(stderr, "  by hand: \"%s\"\n", CASE[i]);
    }
    CHECK_EQ_U(tc_tok_next_piece("", 0), 0);
}

/* ---- the classes, on every code point */

#define N_CP 0x110000u

static size_t utf8_put(uint32_t cp, char *s)
{
    if (cp < 0x80u)    { s[0] = (char)cp; return 1; }
    if (cp < 0x800u)   { s[0] = (char)(0xC0u | (cp >> 6)); s[1] = (char)(0x80u | (cp & 0x3Fu)); return 2; }
    if (cp < 0x10000u) { s[0] = (char)(0xE0u | (cp >> 12)); s[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                         s[2] = (char)(0x80u | (cp & 0x3Fu)); return 3; }
    s[0] = (char)(0xF0u | (cp >> 18));              s[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
    s[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));     s[3] = (char)(0x80u | (cp & 0x3Fu));
    return 4;
}

/* The length of the first piece of: head, then the code points, then tail. */
static size_t probe(const char *head, uint32_t x, uint32_t y, const char *tail, size_t *body)
{
    char s[16];
    size_t n = strlen(head);
    memcpy(s, head, n);
    *body = n + utf8_put(x, s + n);
    if (y != 0) *body += utf8_put(y, s + *body);
    n = strlen(tail);
    memcpy(s + *body, tail, n);
    return tc_tok_next_piece(s, *body + n);
}

/* The class of a code point as the splitter shows it, with no access to its
 * table. After a letter, a letter extends the piece and nothing else does; the
 * same for a digit after a digit. Between a tab and a newline only whitespace
 * lets the three be one piece. 1 letter, 2 number, 3 whitespace, 0 other. */
static int class_shown(uint32_t cp)
{
    size_t b;
    if (probe("a", cp, 0, "", &b) == b) return 1;
    if (probe("1", cp, 0, "", &b) == b) return 2;
    if (probe("\t", cp, 0, "\n", &b) == b + 1) return 3;
    return 0;
}

/* The Unicode version of the classes is part of the tokenizer's definition.
 * It is written in the engine's table, in each fixture and on this line, and
 * a fixture made for another version is no reference for this engine. */
#define UNICODE_DEFINITION "15.0.0"

static bool unicode_agrees(const gguf_t *fx)
{
    gguf_str_t u = { "none", 4 };
    const bool named = gguf_get_str(fx, "fixtures.unicode_version", &u);
    const bool ok = named && gguf_str_eq(u, UNICODE_DEFINITION)
                    && strcmp(tc_tok_unicode_version(), UNICODE_DEFINITION) == 0;
    if (!ok) fprintf(stderr, "  Unicode version: the engine's table %s, the fixture %.*s, this test %s\n",
                     tc_tok_unicode_version(), (int)u.len, u.ptr, UNICODE_DEFINITION);
    return ok;
}

static void section_classes(const gguf_t *fx)
{
    static const char *const NAME[] = { "", "classes.letter", "classes.number", "classes.space" };
    uint8_t *want = calloc(N_CP, 1);
    if (want == NULL) exit(1);
    bool lists_ok = true;
    for (int k = 1; k <= 3; k++) {
        const gguf_tensor_t *t = tensor(fx, NAME[k], GGML_TYPE_I32);
        const int32_t *r = t->data;
        lists_ok = lists_ok && t->n_elem % 2 == 0;
        for (uint64_t i = 0; lists_ok && i + 1 < t->n_elem; i += 2) {
            lists_ok = r[i] >= 0 && r[i] <= r[i + 1] && (uint32_t)r[i + 1] < N_CP;
            for (int32_t c = r[i]; lists_ok && c <= r[i + 1]; c++) {
                lists_ok = want[c] == 0;                    /* the classes are disjoint */
                want[c] = (uint8_t)k;
            }
        }
    }
    CHECK(lists_ok);

    size_t count[4] = { 0 }, wrong[4] = { 0 }, shown = 0;
    for (uint32_t cp = 0; cp < N_CP; cp++) {
        if (cp >= 0xD800u && cp <= 0xDFFFu) { wrong[want[cp]] += want[cp] != 0; continue; }
        const int got = class_shown(cp);
        count[want[cp]]++;
        if (got != want[cp]) {
            wrong[want[cp]]++;
            if (shown++ < 8)
                fprintf(stderr, "  U+%04X is class %d here and class %d in the fixture\n",
                        (unsigned)cp, got, (int)want[cp]);
        }
    }
    for (int k = 0; k <= 3; k++) CHECK_EQ_U(wrong[k], 0);
    CHECK(count[1] > 100000 && count[2] > 1000 && count[3] >= 25);

    /* The contraction suffixes are matched without regard to case, and case is
     * Unicode's: the long s is an s. A suffix is a letter, so the letters are
     * enough to ask. After 'X the piece ends only when X is a suffix. */
    const gguf_tensor_t *one = tensor(fx, "classes.suffix1", GGML_TYPE_I32),
                        *two = tensor(fx, "classes.suffix2", GGML_TYPE_I32);
    const int32_t *s1 = one->data, *s2 = two->data;
    const size_t n1 = (size_t)one->n_elem, n2 = (size_t)two->n_elem / 2;
    bool letters_only = n1 > 0 && n2 > 0 && n2 <= 64 && two->n_elem % 2 == 0;
    for (size_t i = 0; letters_only && i < n1; i++)
        letters_only = s1[i] >= 0 && (uint32_t)s1[i] < N_CP && want[s1[i]] == 1;
    for (size_t i = 0; letters_only && i < 2 * n2; i++)
        letters_only = s2[i] >= 0 && (uint32_t)s2[i] < N_CP && want[s2[i]] == 1;
    CHECK(letters_only);

    static const char FIRST[] = "rRvVlL", SECOND[] = "eElL";
    size_t found1 = 0, extra = 0;
    bool seen2[64] = { false };
    for (uint32_t cp = 0; letters_only && cp < N_CP; cp++) {
        if (want[cp] != 1) continue;
        size_t b;
        if (probe("'", cp, 0, "a", &b) == b) {
            if (found1 < n1 && (uint32_t)s1[found1] == cp) found1++;
            else extra++;
        }
        for (size_t j = 0; j < sizeof FIRST + sizeof SECOND - 2; j++) {
            const bool lead = j < sizeof FIRST - 1;
            const uint32_t x = lead ? (uint32_t)FIRST[j] : cp,
                           y = lead ? cp : (uint32_t)SECOND[j - (sizeof FIRST - 1)];
            if (probe("'", x, y, "a", &b) != b) continue;
            size_t at = 0;
            while (at < n2 && !((uint32_t)s2[2 * at] == x && (uint32_t)s2[2 * at + 1] == y)) at++;
            if (at < n2) seen2[at] = true;
            else extra++;
        }
    }
    size_t found2 = 0;
    for (size_t i = 0; i < n2; i++) found2 += seen2[i];
    CHECK_EQ_U(found1, n1);
    CHECK_EQ_U(found2, n2);
    CHECK_EQ_U(extra, 0);

    gguf_str_t v = { "?", 1 }, src = { "?", 1 };
    gguf_get_str(fx, "fixtures.regex_version", &v);
    gguf_get_str(fx, "fixtures.unicode_source", &src);
    CHECK(unicode_agrees(fx));
    printf("   classes: %zu letters, %zu numbers, %zu whitespace, %zu others, each code point as\n"
           "   Unicode %s has it (the fixture: regex %.*s, less what %.*s\n"
           "   has not assigned); %zu + %zu contraction suffixes\n",
           count[1], count[2], count[3], count[0], tc_tok_unicode_version(),
           (int)v.len, v.ptr, (int)src.len, src.ptr, n1, n2);
    free(want);
}

static void section_contract(const tc_tokenizer_t *t)
{
    static const struct { const char *s; size_t n; } BAD[] = {
        { "a\x80", 2 }, { "\xC3", 1 }, { "\xC0\xAF", 2 }, { "\xE0\x80\x80", 3 },
        { "\xED\xA0\x80", 3 }, { "\xF4\x90\x80\x80", 4 }, { "\xFF", 1 }, { "\xE2\x82", 2 },
    };
    int32_t ids[64];
    size_t n;
    for (size_t i = 0; i < sizeof BAD / sizeof BAD[0]; i++) {
        n = 9;
        CHECK(tc_tok_encode(t, BAD[i].s, BAD[i].n, true, ids, 64, &n, &S) == TC_TOK_BAD_UTF8);
        CHECK_EQ_U(n, 0);
    }
    /* NUL is a character like another */
    CHECK(tc_tok_encode(t, "a\0b", 3, false, ids, 64, &n, &S) == TC_TOK_OK);
    CHECK_EQ_U(n, 3);
    CHECK(tc_tok_encode(t, "", 0, true, ids, 0, &n, &S) == TC_TOK_OK);
    CHECK_EQ_U(n, 0);

    CHECK(tc_tok_encode(t, "qqqq", 4, false, ids, 3, &n, &S) == TC_TOK_NO_ROOM);
    CHECK_EQ_U(n, 0);
    CHECK(tc_tok_encode(t, "<|eot_id|>", 10, true, ids, 0, &n, &S) == TC_TOK_NO_ROOM);
    CHECK(tc_tok_encode(t, "qqqq", 4, false, ids, 4, &n, &S) == TC_TOK_OK);
    CHECK_EQ_U(n, 4);
    arena_t none = { 0 };
    CHECK(tc_tok_encode(t, "qqqq", 4, false, ids, 4, &n, &none) == TC_TOK_NO_SCRATCH);
    CHECK_EQ_U(arena_used(&S), 0);

    /* The whole-piece rule: a token the merges cannot reach is still used. */
    const int32_t zqx = t->n_vocab - 6;
    CHECK(tc_tok_encode(t, "zqx", 3, false, ids, 64, &n, &S) == TC_TOK_OK);
    CHECK(n == 1 && ids[0] == zqx);
    CHECK_EQ_U(tc_ref_bpe(t, "zqx", 3, ids), 3);

    size_t len = 7;
    CHECK(tc_tok_bytes(t, -1, &len) == NULL && len == 0);
    CHECK(tc_tok_bytes(t, t->n_vocab, &len) == NULL && len == 0);
    CHECK(tc_tok_special_id(t, "<|eot_id|>") == t->eos && t->eos >= 0);
    CHECK(tc_tok_special_id(t, "<|begin_of_text|>") == t->bos && t->bos >= 0);
    CHECK(tc_tok_special_id(t, "zqx") == -1);
    CHECK(tc_tok_is_special(t, t->eos) && !tc_tok_is_special(t, 0));
    CHECK(t->add_bos == -1);                        /* the file does not say */

    /* Heap against definition on long pieces, where most joins happen, and a
     * piece long enough that a quadratic encoder would be felt. */
    static const char POOL[] = "theisandofrc";
    char buf[600];
    int merged = 0;
    for (int k = 0; k < 200; k++) {
        const size_t m = 16 + rnd() % (sizeof buf - 16);
        for (size_t i = 0; i < m; i++) buf[i] = POOL[rnd() % (sizeof POOL - 1)];
        const int r = heap_matches_ref(t, buf, m);
        CHECK(r >= 0);
        merged += r > 0;
    }
    CHECK(merged == 200);
    const size_t big = 200000;
    char *s = malloc(big);
    int32_t *out = malloc(big * sizeof *out);
    if (s == NULL || out == NULL) exit(1);
    for (size_t i = 0; i < big; i++) s[i] = POOL[rnd() % (sizeof POOL - 1)];
    CHECK(tc_tok_encode(t, s, big, false, out, big, &n, &S) == TC_TOK_OK);
    CHECK(n > 0 && n < big);
    free(s); free(out);
}

/* Each edit makes the file one that must be refused; the message must say why.
 * The parsed descriptors are edited in memory and put back. */
static void refused(const gguf_t *g, const char *needle)
{
    const size_t mark = arena_mark(&A);
    tc_tokenizer_t t;
    const bool ok = tc_tok_load(&t, g, &A);
    CHECK(!ok);
    const bool says = !ok && strstr(t.err, needle) != NULL;
    CHECK(says);
    if (!says) fprintf(stderr, "  expected \"%s\", got \"%s\"\n", needle, ok ? "loaded" : t.err);
    arena_release(&A, mark);
}

static void section_refusals(gguf_t *g)
{
#define STR(lit) ((gguf_str_t){ lit, sizeof lit - 1 })
#define WITH(lvalue, value, needle) do {                                      \
        const __typeof__(lvalue) keep_ = (lvalue);                            \
        (lvalue) = (value); refused(g, needle); (lvalue) = keep_;             \
    } while (0)
    static const char *const KEY[] = { "tokenizer.ggml.model", "tokenizer.ggml.pre",
        "tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges" };
    for (size_t i = 0; i < sizeof KEY / sizeof KEY[0]; i++) {
        gguf_kv_t *kv = (gguf_kv_t *)gguf_find(g, KEY[i]);
        CHECK(kv != NULL);
        if (kv == NULL) return;
        const gguf_str_t keep = kv->key;
        kv->key = STR("x");
        refused(g, KEY[i]);
        kv->key = keep;
    }
    gguf_kv_t *model = (gguf_kv_t *)gguf_find(g, KEY[0]), *pre = (gguf_kv_t *)gguf_find(g, KEY[1]),
              *bos = (gguf_kv_t *)gguf_find(g, "tokenizer.ggml.bos_token_id");
    gguf_arr_t *tok = &((gguf_kv_t *)gguf_find(g, KEY[2]))->v.arr,
               *typ = &((gguf_kv_t *)gguf_find(g, KEY[3]))->v.arr,
               *mrg = &((gguf_kv_t *)gguf_find(g, KEY[4]))->v.arr;
    WITH(model->v.str, STR("llama"), "'llama' not implemented");
    WITH(pre->v.str, STR("qwen2"), "'qwen2' not implemented");
    WITH(typ->len, typ->len - 1, "token types for");
    WITH(tok->strs[0], STR(""), "is empty");
    WITH(tok->strs[0], STR("\xE4\xB8\xAD"), "byte alphabet");
    WITH(tok->strs[0], STR("\""), "same bytes");            /* token 1 is '"' */
    WITH(tok->strs[0], STR("!!!!"), "no token for byte 0x21");
    WITH(mrg->strs[0], STR("ab"), "is not a pair");
    WITH(mrg->strs[0], STR(" b"), "is not a pair");
    WITH(mrg->strs[0], STR("~ ~"), "are not tokens");
    WITH(mrg->strs[1], mrg->strs[0], "listed twice");
    WITH(bos->v.u32, 1u << 20, "bos_token_id");
    int32_t *types = malloc((size_t)typ->len * sizeof *types);
    if (types == NULL) exit(1);
    memcpy(types, typ->data, (size_t)typ->len * sizeof *types);
    types[5] = 6;
    WITH(typ->data, types, "type 6");
    free(types);
#undef WITH
#undef STR
    tc_tokenizer_t t;
    arena_t tiny = arena_create(16384, "tiny");
    CHECK(!tc_tok_load(&t, g, &tiny) && strstr(t.err, "arena exhausted") != NULL);
    arena_destroy(&tiny);
    CHECK(tc_tok_load(&t, g, &A));                  /* every edit was undone */
}

/* ---- the tokens that end a run */

static tc_tok_stop_t STOP_GOT[TC_TOK_MAX_STOP];

/* Load the file as it is edited now. The number of end tokens, which are left
 * in STOP_GOT; -1 with the reason in err when the file is refused. */
static int stops(const gguf_t *g, char *err, size_t cap)
{
    const size_t mark = arena_mark(&A);
    tc_tokenizer_t t;
    const bool ok = tc_tok_load(&t, g, &A);
    arena_release(&A, mark);
    snprintf(err, cap, "%s", ok ? "" : t.err);
    if (!ok) return -1;
    memcpy(STOP_GOT, t.stop, sizeof STOP_GOT);
    return (int)t.n_stop;
}

static bool stop_is(const gguf_t *g, int n, const tc_tok_stop_t *want)
{
    char err[256];
    bool ok = stops(g, err, sizeof err) == n;
    for (int i = 0; ok && i < n; i++)
        ok = STOP_GOT[i].id == want[i].id && STOP_GOT[i].why == want[i].why;
    if (!ok) fprintf(stderr, "  stop set: expected %d tokens%s%s\n", n, *err ? "; refused: " : "", err);
    return ok;
}

static bool stop_refused(const gguf_t *g, const char *needle)
{
    char err[256];
    const bool ok = stops(g, err, sizeof err) == -1 && strstr(err, needle) != NULL;
    if (!ok) fprintf(stderr, "  stop set: expected a refusal with \"%s\", got \"%s\"\n", needle, err);
    return ok;
}

/* The fixture's vocabulary ends with: 442 zqx (normal), 443 <|begin_of_text|>,
 * 444 <|end_of_text|>, 445 <|eot_id|> (control), 446 <mark>, 447 <mark>+ (user
 * defined). Its keys name 443 as BOS and 445 as EOS. */
static void section_stop(gguf_t *g, const tc_tokenizer_t *t)
{
#define STR(lit) ((gguf_str_t){ lit, sizeof lit - 1 })
#define SET(...) (sizeof (tc_tok_stop_t[]){ __VA_ARGS__ } / sizeof(tc_tok_stop_t)), (tc_tok_stop_t[]){ __VA_ARGS__ }
    const uint32_t EOS = TC_STOP_EOS, EOT = TC_STOP_EOT, EOM = TC_STOP_EOM, NAME = TC_STOP_NAME;
    CHECK(tc_tok_special_id(t, "<|end_of_text|>") == 444 && tc_tok_special_id(t, "<|eot_id|>") == 445);
    CHECK(t->eos == 445 && t->eot == -1 && t->eom == -1);

    /* As the file is: one end token by its key and its name, one by its name
     * alone. Stopping at the key's token only would run past the other. */
    CHECK(stop_is(g, SET({ 444, NAME }, { 445, EOS | NAME })));
    CHECK(tc_tok_stop_why(t, 444) == NAME && tc_tok_stop_why(t, 445) == (EOS | NAME));
    CHECK(tc_tok_stop_why(t, 443) == 0 && tc_tok_stop_why(t, 446) == 0 && tc_tok_stop_why(t, 0) == 0);
    CHECK(tc_tok_stop_why(t, -1) == 0 && tc_tok_stop_why(t, t->n_vocab) == 0);
    char buf[128], small[8];
    CHECK_STR(tc_tok_stop_str(EOS | NAME, buf, sizeof buf), "the file's eos_token_id; a Llama-3 end token by name");
    CHECK_STR(tc_tok_stop_str(NAME, buf, sizeof buf), "a Llama-3 end token by name");
    CHECK_STR(tc_tok_stop_str(0, buf, sizeof buf), "");
    CHECK_STR(tc_tok_stop_str(EOS | EOT | EOM | NAME, buf, sizeof buf),
              "the file's eos_token_id; the file's eot_token_id; the file's eom_token_id; "
              "a Llama-3 end token by name");
    CHECK(strlen(tc_tok_stop_str(EOS | NAME, small, sizeof small)) == 7);     /* cut, not overrun */

    gguf_kv_t *bos = (gguf_kv_t *)gguf_find(g, "tokenizer.ggml.bos_token_id"),
              *eos = (gguf_kv_t *)gguf_find(g, "tokenizer.ggml.eos_token_id");
    gguf_arr_t *tok = &((gguf_kv_t *)gguf_find(g, "tokenizer.ggml.tokens"))->v.arr,
               *typ = &((gguf_kv_t *)gguf_find(g, "tokenizer.ggml.token_type"))->v.arr;
    int32_t *types = malloc((size_t)typ->len * sizeof *types);
    if (types == NULL || bos == NULL || eos == NULL) exit(1);
    memcpy(types, typ->data, (size_t)typ->len * sizeof *types);
    const void *const file_types = typ->data;
    typ->data = types;
    const gguf_str_t bos_key = bos->key, eos_key = eos->key, t442 = tok->strs[442],
                     t444 = tok->strs[444], t445 = tok->strs[445];

    /* ---- the keys. Each is the file's own word, and is taken when present. */
    eos->key = STR("x");                                    /* no key at all */
    CHECK(stop_is(g, SET({ 444, NAME }, { 445, NAME })));
    eos->key = STR("tokenizer.ggml.eot_token_id");
    CHECK(stop_is(g, SET({ 444, NAME }, { 445, EOT | NAME })));
    eos->key = STR("tokenizer.ggml.eom_token_id");
    CHECK(stop_is(g, SET({ 444, NAME }, { 445, EOM | NAME })));
    eos->key = eos_key;
    bos->key = STR("tokenizer.ggml.eot_token_id");          /* a third token, by key alone */
    CHECK(stop_is(g, SET({ 443, EOT }, { 444, NAME }, { 445, EOS | NAME })));
    bos->key = STR("tokenizer.ggml.eom_token_id");
    CHECK(stop_is(g, SET({ 443, EOM }, { 444, NAME }, { 445, EOS | NAME })));
    bos->v.u32 = 445;                                       /* two keys, one token */
    CHECK(stop_is(g, SET({ 444, NAME }, { 445, EOS | EOM | NAME })));
    bos->v.u32 = 1u << 20;
    CHECK(stop_refused(g, "'tokenizer.ggml.eom_token_id' is not a token"));
    bos->key = STR("tokenizer.ggml.eot_token_id");
    CHECK(stop_refused(g, "'tokenizer.ggml.eot_token_id' is not a token"));
    bos->v.u32 = 443;
    bos->key = bos_key;

    /* ---- the names: these three spellings and no other. */
    tok->strs[444] = STR("<|eom_id|>");
    CHECK(stop_is(g, SET({ 444, NAME }, { 445, EOS | NAME })));
    tok->strs[444] = STR("<|im_end|>");                     /* another family's end token */
    CHECK(stop_is(g, SET({ 445, EOS | NAME })));
    tok->strs[444] = STR("<|END_OF_TEXT|>");
    CHECK(stop_is(g, SET({ 445, EOS | NAME })));
    tok->strs[445] = STR("<|end|>");                        /* the key still names it */
    CHECK(stop_is(g, SET({ 445, EOS })));
    eos->key = STR("x");                                    /* nothing ends a run */
    CHECK(stop_is(g, 0, NULL));
    eos->key = eos_key;
    tok->strs[444] = t444;
    tok->strs[445] = t445;

    /* ---- an end token that is not a control token is refused, by key or by
     * name: text could spell it, or the merges could produce it. */
    types[444] = TC_TOK_USER;
    CHECK(stop_refused(g, "token 444 '<|end_of_text|>' of type 4: an end token must be a control token"));
    types[444] = TC_TOK_CONTROL;
    tok->strs[442] = STR("<|eom_id|>");                     /* a normal token with the name */
    CHECK(stop_refused(g, "token 442 '<|eom_id|>' of type 1: an end token must be a control token"));
    tok->strs[442] = t442;
    eos->v.u32 = 446;                                       /* the key names <mark> */
    CHECK(stop_refused(g, "tokenizer.ggml.eos_token_id is token 446 '<mark>' of type 4"));
    eos->v.u32 = 442;
    CHECK(stop_refused(g, "tokenizer.ggml.eos_token_id is token 442 'zqx' of type 1"));
    eos->v.u32 = 445;

    typ->data = file_types;
    free(types);
    CHECK(stop_is(g, SET({ 444, NAME }, { 445, EOS | NAME })));     /* every edit was undone */
    printf("   stop set: <|end_of_text|> by name, <|eot_id|> by key and name; 3 keys, 3 names,\n"
           "   and an end token that is not a control token is refused\n");
#undef SET
#undef STR
}

static void section_real(void)
{
    const char *path = getenv("TC_REAL_GGUF");
    if (path == NULL || *path == '\0') {
        printf("   \033[33mSKIP\033[0m real vocabulary: set TC_REAL_GGUF to a Llama-3 GGUF to run it\n");
        return;
    }
    gguf_t g, fx;
    tc_tokenizer_t t;
    const bool opened = gguf_open(&g, path, &A);
    CHECK(opened);                                  /* asked for, so required */
    if (!opened) { fprintf(stderr, "  TC_REAL_GGUF: %s\n", g.err); return; }
    const bool loaded = tc_tok_load(&t, &g, &A);
    CHECK(loaded);
    if (!loaded) { fprintf(stderr, "  TC_REAL_GGUF: %s\n", t.err); return; }
    /* The stop set, worked out here from the file's keys and the three names,
     * and held against what the loader made of them. */
    static const char *const KEY[] = { "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                       "tokenizer.ggml.eom_token_id" };
    static const char *const NAME[] = { "<|end_of_text|>", "<|eot_id|>", "<|eom_id|>" };
    static const uint32_t BIT[] = { TC_STOP_EOS, TC_STOP_EOT, TC_STOP_EOM };
    int32_t want_id[6], named[3];
    uint32_t want_why[6];
    int n_want = 0;
    for (int k = 0; k < 6; k++) {
        uint64_t v = 0;
        int32_t id = -1;
        if (k < 3 && gguf_get_u64(&g, KEY[k], &v)) id = (int32_t)v;
        if (k >= 3) id = named[k - 3] = tc_tok_special_id(&t, NAME[k - 3]);
        if (id < 0) continue;
        int at = 0;
        while (at < n_want && want_id[at] != id) at++;
        if (at == n_want) { want_id[n_want] = id; want_why[n_want++] = 0; }
        want_why[at] |= k < 3 ? BIT[k] : TC_STOP_NAME;
    }
    CHECK_EQ_U(t.n_stop, n_want);
    for (int i = 0; i < n_want; i++) CHECK(tc_tok_stop_why(&t, want_id[i]) == want_why[i]);
    for (int32_t i = 0; i < t.n_stop; i++) {
        char why[128];
        size_t len;
        const char *b = tc_tok_bytes(&t, t.stop[i].id, &len);
        CHECK(t.type[t.stop[i].id] == TC_TOK_CONTROL && (i == 0 || t.stop[i - 1].id < t.stop[i].id));
        printf("   real vocabulary: stops at %d '%.*s': %s\n", (int)t.stop[i].id, (int)len, b,
               tc_tok_stop_str(t.stop[i].why, why, sizeof why));
    }
    /* A Llama 3.1 vocabulary has all three names, at the ids another engine
     * listed as its end-of-generation tokens for this vocabulary. */
    if (t.n_vocab == 128256 && named[0] >= 0 && named[1] >= 0 && named[2] >= 0)
        CHECK(t.n_stop == 3 && t.stop[0].id == 128001 && t.stop[1].id == 128008 && t.stop[2].id == 128009
              && named[0] == 128001 && named[1] == 128009 && named[2] == 128008);
    gguf_close(&g);                                 /* the tables are copies */
    if (!gguf_open(&fx, FX_REAL, &A)) { fprintf(stderr, "  %s\n", fx.err); exit(1); }
    CHECK(unicode_agrees(&fx));
    CHECK_EQ_U(t.n_vocab, gguf_u64_or(&fx, "real.n_vocab", 0));
    CHECK_EQ_U(t.n_merges, gguf_u64_or(&fx, "real.n_merges", 0));

    const texts_t tx = texts(&fx, "plain");
    const rows_t ids = rows(&fx, "plain.ids");
    for (size_t i = 0; i < tx.n; i++)
        CHECK(encode_matches(&t, tx.bytes + tx.off[i], (size_t)(tx.off[i + 1] - tx.off[i]),
                             false, ids, i));
    printf("   real vocabulary: %d tokens, %d merges; %zu texts, %d ids exact\n",
           (int)t.n_vocab, (int)t.n_merges, tx.n, (int)ids.off[ids.rows]);
    const size_t differ = special_texts(&t, &fx, "special");
    printf("   real vocabulary: %zu texts with special tokens, ids exact both ways"
           " (%zu read differently)\n", texts(&fx, "special").n, differ);

    /* Do the merges reach every token from its bytes? Where they do not, the
     * whole-piece rule changes the output, so the count says what it is worth. */
    int unreached = 0, normal = 0;
    int32_t buf[512];
    for (int32_t id = 0; id < t.n_vocab; id++) {
        size_t n;
        const char *b = tc_tok_bytes(&t, id, &n);
        if (tc_tok_is_special(&t, id) || n > 512) continue;
        normal++;
        unreached += !(tc_ref_bpe(&t, b, n, buf) == 1 && buf[0] == id);
    }
    printf("   real vocabulary: %d of %d normal tokens are not reached by the merges\n",
           unreached, normal);
    gguf_close(&fx);
}

int main(void)
{
    A = arena_create(256ull << 20, "tables");
    S = arena_create(64ull << 20, "scratch");
    CHECK(arena_ok(&A) && arena_ok(&S));

    gguf_t g;
    tc_tokenizer_t t;
    if (!gguf_open(&g, FX_TINY, &A)) { fprintf(stderr, "  %s\n", g.err); return 1; }
    const bool loaded = tc_tok_load(&t, &g, &A);
    CHECK(loaded);
    if (!loaded) { fprintf(stderr, "  %s\n", t.err); return 1; }

    section_by_hand();
    section_classes(&g);
    section_fixture(&t, &g);
    section_server(&t);
    section_variant(&g);
    section_contract(&t);
    section_refusals(&g);
    section_stop(&g, &t);
    gguf_close(&g);
    section_real();

    arena_destroy(&A);
    arena_destroy(&S);
    TT_DONE();
}
