#include "tokenizer.h"

#include <stdio.h>
#include <string.h>

#include "unicode_tables.h"

#define ERR(t, ...) (snprintf((t)->err, sizeof (t)->err, __VA_ARGS__), false)

/* ------------------------------------------------------------------ utf-8 */

/* One code point, strictly: overlong forms, surrogates and anything past
 * U+10FFFF are refused. Returns the length, 0 when the bytes are not UTF-8. */
static size_t utf8_get(const unsigned char *s, size_t n, uint32_t *cp)
{
    if (n == 0) return 0;
    const uint32_t c = s[0];
    if (c < 0x80u) { *cp = c; return 1; }
    size_t len;
    uint32_t v, min;
    if      ((c & 0xE0u) == 0xC0u) { len = 2; v = c & 0x1Fu; min = 0x80u; }
    else if ((c & 0xF0u) == 0xE0u) { len = 3; v = c & 0x0Fu; min = 0x800u; }
    else if ((c & 0xF8u) == 0xF0u) { len = 4; v = c & 0x07u; min = 0x10000u; }
    else return 0;
    if (n < len) return 0;
    for (size_t i = 1; i < len; i++) {
        if ((s[i] & 0xC0u) != 0x80u) return 0;
        v = (v << 6) | (s[i] & 0x3Fu);
    }
    if (v < min || v > 0x10FFFFu || (v >= 0xD800u && v <= 0xDFFFu)) return 0;
    *cp = v;
    return len;
}

/* ----------------------------------------------------------- stage 1: split */

static bool in_ranges(const uc_range_t *r, int n, uint32_t cp)
{
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (cp < r[mid].lo)      hi = mid - 1;
        else if (cp > r[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

typedef enum { C_END, C_NEWLINE, C_SPACE, C_LETTER, C_NUMBER, C_OTHER } cls_t;

/* Class and length of the code point at s. C_NEWLINE is \r or \n, which are
 * whitespace too; C_SPACE is the rest of \s. The three tables are disjoint,
 * and \r, \n and the space are in uc_space: the generator refuses to write
 * them otherwise, and the code below relies on it. */
static cls_t classify(const unsigned char *s, size_t n, uint32_t *cp, size_t *len)
{
    *len = utf8_get(s, n, cp);
    if (*len == 0) {
        if (n == 0) { *cp = 0; return C_END; }
        *len = 1; *cp = 0xFFFDu;            /* not reached from tc_tok_encode */
        return C_OTHER;
    }
    if (*cp == '\r' || *cp == '\n')                 return C_NEWLINE;
    if (in_ranges(uc_space,  UC_SPACE_N,  *cp))     return C_SPACE;
    if (in_ranges(uc_letter, UC_LETTER_N, *cp))     return C_LETTER;
    if (in_ranges(uc_number, UC_NUMBER_N, *cp))     return C_NUMBER;
    return C_OTHER;
}

/* 's 't 're 've 'm 'll 'd in any case. U+017F, the long s, case-folds to 's'
 * and so matches it, as it does in a Unicode regex engine. */
static size_t contraction(const unsigned char *s, size_t n)
{
    if (n < 2 || s[0] != '\'') return 0;
    const unsigned char a = (unsigned char)(s[1] | 0x20u);
    const bool a_alpha = (s[1] >= 'A' && s[1] <= 'Z') || (s[1] >= 'a' && s[1] <= 'z');
    if (a_alpha) {
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        if (n >= 3 && ((s[2] >= 'A' && s[2] <= 'Z') || (s[2] >= 'a' && s[2] <= 'z'))) {
            const unsigned char b = (unsigned char)(s[2] | 0x20u);
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l'))
                return 3;
        }
        return 0;
    }
    return (n >= 3 && s[1] == 0xC5u && s[2] == 0xBFu) ? 3 : 0;
}

/* The alternatives in the pattern's order; the first that matches wins, as in
 * a backtracking regex. */
size_t tc_tok_next_piece(const char *text, size_t n)
{
    const unsigned char *s = (const unsigned char *)text;
    if (n == 0) return 0;

    size_t len = contraction(s, n);
    if (len != 0) return len;

    uint32_t cp, cp1;
    size_t l0, l1;
    const cls_t c0 = classify(s, n, &cp, &l0);
    const cls_t c1 = classify(s + l0, n - l0, &cp1, &l1);

    /* [^\r\n\p{L}\p{N}]?\p{L}+ */
    if (c0 == C_LETTER || (c1 == C_LETTER && (c0 == C_OTHER || c0 == C_SPACE))) {
        size_t p = l0, l;
        while (classify(s + p, n - p, &cp, &l) == C_LETTER) p += l;
        return p;
    }
    /* \p{N}{1,3} */
    if (c0 == C_NUMBER) {
        size_t p = l0, l;
        for (int k = 1; k < 3 && classify(s + p, n - p, &cp, &l) == C_NUMBER; k++) p += l;
        return p;
    }
    /* " ?[^\s\p{L}\p{N}]+[\r\n]*" */
    if (c0 == C_OTHER || (cp == ' ' && c1 == C_OTHER)) {
        size_t p = c0 == C_OTHER ? 0 : l0, l;
        while (classify(s + p, n - p, &cp, &l) == C_OTHER)   p += l;
        while (classify(s + p, n - p, &cp, &l) == C_NEWLINE) p += l;
        return p;
    }

    /* Whitespace. One walk of the run finds what all three remaining
     * alternatives need: the end of its last newline, its end, and where its
     * last character starts. */
    size_t p = 0, last = 0, after_newline = 0, l;
    for (;;) {
        const cls_t c = classify(s + p, n - p, &cp, &l);
        if (c != C_NEWLINE && c != C_SPACE) break;
        last = p;
        p += l;
        if (c == C_NEWLINE) after_newline = p;
    }
    if (after_newline != 0) return after_newline;       /* \s*[\r\n]+         */
    if (p == n || last == 0) return p;                  /* \s+ at the end, or
                                                         * one character      */
    return last;                                        /* \s+(?!\S)          */
}

/* ----------------------------------------------------------------- tables */

/* GPT-2's printable spelling of a byte: the vocabulary is stored as text, so
 * the 68 bytes that are not printable Latin-1 are written as U+0100 + n, in
 * byte order. */
static bool byte_is_plain(uint32_t b)
{
    return (b >= 0x21u && b <= 0x7Eu) || (b >= 0xA1u && b <= 0xACu) ||
           (b >= 0xAEu && b <= 0xFFu);
}

/* Undo it for one token. Returns the byte count, or SIZE_MAX when the string
 * holds a code point that spells no byte. */
static size_t unspell(const uint8_t shifted[68], gguf_str_t s, unsigned char *dst)
{
    size_t n = 0;
    const unsigned char *p = (const unsigned char *)s.ptr;
    for (size_t i = 0; i < (size_t)s.len;) {
        uint32_t cp;
        const size_t l = utf8_get(p + i, (size_t)s.len - i, &cp);
        if (l == 0) return SIZE_MAX;
        if (cp < 0x100u && byte_is_plain(cp))        dst[n++] = (unsigned char)cp;
        else if (cp >= 0x100u && cp < 0x100u + 68u)  dst[n++] = shifted[cp - 0x100u];
        else return SIZE_MAX;
        i += l;
    }
    return n;
}

static uint32_t hash_bytes(const unsigned char *s, size_t n)
{
    uint64_t h = 1469598103934665603ull;            /* FNV-1a */
    for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 1099511628211ull; }
    return (uint32_t)(h ^ (h >> 32));
}

static uint32_t hash_pair(int32_t l, int32_t r)
{
    uint64_t h = ((uint64_t)(uint32_t)l << 32) | (uint32_t)r;
    h ^= h >> 33; h *= 0xff51afd7ed558ccdull; h ^= h >> 33;
    return (uint32_t)h;
}

/* A power of two at least twice n, so a probe always ends. */
static uint32_t table_size(uint32_t n)
{
    uint32_t s = 16;
    while (s < 2u * n) s <<= 1;
    return s;
}

static int32_t find_bytes(const tc_tokenizer_t *t, const unsigned char *s, size_t n)
{
    for (uint32_t i = hash_bytes(s, n) & t->by_bytes_mask;; i = (i + 1) & t->by_bytes_mask) {
        const int32_t id = t->by_bytes[i];
        if (id < 0) return -1;
        if (t->span[id].len == n && memcmp(t->bytes + t->span[id].off, s, n) == 0) return id;
    }
}

static const tc_tok_merge_t *find_merge(const tc_tokenizer_t *t, int32_t l, int32_t r)
{
    for (uint32_t i = hash_pair(l, r) & t->merges_mask;; i = (i + 1) & t->merges_mask) {
        const tc_tok_merge_t *m = &t->merges[i];
        if (m->id < 0) return NULL;
        if (m->left == l && m->right == r) return m;
    }
}

/* An array the file must have, of the element type it must have. */
static const gguf_arr_t *want_arr(tc_tokenizer_t *t, const gguf_t *g, const char *key,
                                  gguf_type_t type)
{
    const gguf_kv_t *kv = gguf_find(g, key);
    if (kv == NULL || kv->type != GGUF_T_ARRAY || kv->v.arr.type != type) {
        ERR(t, "no %s array '%s'", gguf_type_name(type), key);
        return NULL;
    }
    return &kv->v.arr;
}

/* An optional token id. Absent is -1; present and out of range is an error. */
static bool get_id(tc_tokenizer_t *t, const gguf_t *g, const char *key, int32_t *out)
{
    *out = -1;
    if (gguf_find(g, key) == NULL) return true;
    uint64_t v;
    if (!gguf_get_u64(g, key, &v) || v >= (uint64_t)t->n_vocab)
        return ERR(t, "'%s' is not a token of this vocabulary", key);
    *out = (int32_t)v;
    return true;
}

/* The end tokens of the Llama 3 and 3.1 prompt format (tokenizer.h says why
 * there is a list of names at all, and why it is these three). */
static const char *const END_NAME[] = { "<|end_of_text|>", "<|eot_id|>", "<|eom_id|>" };

static bool add_stop(tc_tokenizer_t *t, int32_t id, uint32_t why, const char *what)
{
    if (id < 0) return true;
    if (t->type[id] != TC_TOK_CONTROL) {
        char nm[48];
        return ERR(t, "%s is token %d '%s' of type %d: an end token must be a control token"
                   " (type 3)", what, (int)id,
                   gguf_str_cstr(nm, sizeof nm, (gguf_str_t){ (const char *)t->bytes + t->span[id].off,
                                                              t->span[id].len }), (int)t->type[id]);
    }
    int32_t i = 0;
    while (i < t->n_stop && t->stop[i].id < id) i++;
    if (i < t->n_stop && t->stop[i].id == id) { t->stop[i].why |= why; return true; }
    for (int32_t j = t->n_stop++; j > i; j--) t->stop[j] = t->stop[j - 1];
    t->stop[i] = (tc_tok_stop_t){ id, why };
    return true;
}

bool tc_tok_load(tc_tokenizer_t *t, const gguf_t *g, arena_t *a)
{
    memset(t, 0, sizeof *t);
    char nm[64];

    /* Which algorithm, and which split pattern. Neither is defaulted: another
     * pre-tokenizer encodes most text identically and some of it differently,
     * which is exactly the kind of wrong nobody notices. */
    gguf_str_t s;
    if (!gguf_get_str(g, "tokenizer.ggml.model", &s))
        return ERR(t, "no tokenizer.ggml.model");
    if (!gguf_str_eq(s, "gpt2"))
        return ERR(t, "tokenizer model '%s' not implemented (only gpt2, byte-level BPE)",
                   gguf_str_cstr(nm, sizeof nm, s));
    if (!gguf_get_str(g, "tokenizer.ggml.pre", &s))
        return ERR(t, "no tokenizer.ggml.pre — the split pattern must not be guessed");
    if (!gguf_str_eq(s, "llama-bpe"))
        return ERR(t, "pre-tokenizer '%s' not implemented (only llama-bpe)",
                   gguf_str_cstr(nm, sizeof nm, s));

    const gguf_arr_t *toks  = want_arr(t, g, "tokenizer.ggml.tokens", GGUF_T_STRING);
    if (toks == NULL) return false;
    const gguf_arr_t *types = want_arr(t, g, "tokenizer.ggml.token_type", GGUF_T_INT32);
    if (types == NULL) return false;
    const gguf_arr_t *mrg   = want_arr(t, g, "tokenizer.ggml.merges", GGUF_T_STRING);
    if (mrg == NULL) return false;
    if (toks->len == 0 || toks->len > (1u << 28) || mrg->len > (1u << 28))
        return ERR(t, "implausible vocabulary: %llu tokens, %llu merges",
                   (unsigned long long)toks->len, (unsigned long long)mrg->len);
    if (types->len != toks->len)
        return ERR(t, "%llu token types for %llu tokens",
                   (unsigned long long)types->len, (unsigned long long)toks->len);
    t->n_vocab  = (int32_t)toks->len;
    t->n_merges = (int32_t)mrg->len;
    const uint32_t V = (uint32_t)t->n_vocab, G = (uint32_t)t->n_merges;

    uint64_t text_bytes = 0;
    for (uint32_t i = 0; i < V; i++) text_bytes += toks->strs[i].len;
    if (text_bytes > UINT32_MAX) return ERR(t, "implausible vocabulary text");

    const uint32_t bs = table_size(V), ms = table_size(G);
    t->bytes    = arena_alloc(a, (size_t)text_bytes + 1, 1);
    t->span     = arena_alloc(a, V * sizeof *t->span, _Alignof(tc_tok_span_t));
    t->type     = arena_alloc(a, V * sizeof *t->type, _Alignof(int32_t));
    t->special  = arena_alloc(a, V * sizeof *t->special, _Alignof(int32_t));
    t->by_bytes = arena_alloc(a, bs * sizeof *t->by_bytes, _Alignof(int32_t));
    t->merges   = arena_alloc(a, ms * sizeof *t->merges, _Alignof(tc_tok_merge_t));
    if (!t->bytes || !t->span || !t->type || !t->special || !t->by_bytes || !t->merges)
        return ERR(t, "arena exhausted (tokenizer)");
    t->by_bytes_mask = bs - 1;
    t->merges_mask   = ms - 1;
    memcpy(t->type, types->data, V * sizeof *t->type);
    for (uint32_t i = 0; i < bs; i++) t->by_bytes[i] = -1;
    for (uint32_t i = 0; i < ms; i++) t->merges[i].id = -1;
    for (int b = 0; b < 256; b++) t->byte_id[b] = -1;

    uint8_t shifted[68];
    for (uint32_t b = 0, n = 0; b < 256; b++)
        if (!byte_is_plain(b)) shifted[n++] = (uint8_t)b;

    /* ---- tokens. A normal token is spelled in the byte alphabet. A control
     * or user-defined token is literal text and is kept out of the byte table:
     * the only way to one is tc_tok_encode's cut of the text, which is where
     * the rule about who may spell it lives. */
    uint32_t used = 0;
    for (uint32_t i = 0; i < V; i++) {
        const gguf_str_t str = toks->strs[i];
        size_t n;
        if (str.len == 0) return ERR(t, "token %u is empty", i);
        if (t->type[i] == TC_TOK_NORMAL) {
            n = unspell(shifted, str, t->bytes + used);
            if (n == SIZE_MAX)
                return ERR(t, "token %u is not spelled in the byte alphabet", i);
        } else if (t->type[i] == TC_TOK_CONTROL || t->type[i] == TC_TOK_USER) {
            n = (size_t)str.len;
            memcpy(t->bytes + used, str.ptr, n);
            t->special[t->n_special++] = (int32_t)i;
            t->n_user += t->type[i] == TC_TOK_USER;
        } else {
            static const char *const NAME[] = { "undefined", "", "unknown", "", "", "unused", "byte" };
            const int32_t ty = t->type[i];
            return ERR(t, "token %u has type %d (%s), which is not implemented: only normal (1),"
                       " control (3) and user defined (4)", i, (int)ty,
                       ty >= 0 && ty <= 6 ? NAME[ty] : "not a type of the format");
        }
        t->span[i].off = used;
        t->span[i].len = (uint32_t)n;
        if (t->type[i] == TC_TOK_NORMAL) {
            const int32_t dup = find_bytes(t, t->bytes + used, n);
            if (dup >= 0) return ERR(t, "tokens %d and %u are the same bytes", (int)dup, i);
            uint32_t h = hash_bytes(t->bytes + used, n) & t->by_bytes_mask;
            while (t->by_bytes[h] >= 0) h = (h + 1) & t->by_bytes_mask;
            t->by_bytes[h] = (int32_t)i;
            if (n == 1) t->byte_id[t->bytes[used]] = (int32_t)i;
        }
        used += (uint32_t)n;
    }
    for (int b = 0; b < 256; b++)
        if (t->byte_id[b] < 0)
            return ERR(t, "no token for byte 0x%02X: some text could not be encoded", (unsigned)b);

    /* Longest first: the order tc_tok_encode looks for them in. The sort keeps
     * equal lengths in the order of their ids. Insertion sort: a few hundred,
     * already nearly in order. */
    for (int32_t i = 1; i < t->n_special; i++) {
        const int32_t id = t->special[i];
        int32_t j = i;
        for (; j > 0 && t->span[t->special[j - 1]].len < t->span[id].len; j--)
            t->special[j] = t->special[j - 1];
        t->special[j] = id;
    }

    /* ---- merges: "left right", in rank order. The separator is the only
     * space, because the byte alphabet spells 0x20 as U+0120. */
    const size_t mark = arena_mark(a);
    for (uint32_t i = 0; i < G; i++) {
        const gguf_str_t m = mrg->strs[i];
        const char *sp = m.len == 0 ? NULL : memchr(m.ptr, ' ', (size_t)m.len);
        if (sp == NULL) return ERR(t, "merge %u is not a pair", i);
        const gguf_str_t l = { m.ptr, (uint64_t)(sp - m.ptr) };
        const gguf_str_t r = { sp + 1, m.len - l.len - 1 };
        unsigned char *buf = arena_alloc(a, (size_t)m.len, 1);
        if (buf == NULL) return ERR(t, "arena exhausted (merges)");
        const size_t nl = unspell(shifted, l, buf);
        const size_t nr = nl == SIZE_MAX ? SIZE_MAX : unspell(shifted, r, buf + nl);
        if (nl == SIZE_MAX || nr == SIZE_MAX || nl == 0 || nr == 0)
            return ERR(t, "merge %u is not a pair in the byte alphabet", i);
        const int32_t li = find_bytes(t, buf, nl), ri = find_bytes(t, buf + nl, nr),
                      id = find_bytes(t, buf, nl + nr);
        arena_release(a, mark);
        if (li < 0 || ri < 0 || id < 0)
            return ERR(t, "merge %u: its parts or its result are not tokens", i);
        if (find_merge(t, li, ri) != NULL) return ERR(t, "merge %u is listed twice", i);
        uint32_t h = hash_pair(li, ri) & t->merges_mask;
        while (t->merges[h].id >= 0) h = (h + 1) & t->merges_mask;
        t->merges[h] = (tc_tok_merge_t){ li, ri, (int32_t)i, id };
    }

    if (!get_id(t, g, "tokenizer.ggml.bos_token_id", &t->bos) ||
        !get_id(t, g, "tokenizer.ggml.eos_token_id", &t->eos) ||
        !get_id(t, g, "tokenizer.ggml.eot_token_id", &t->eot) ||
        !get_id(t, g, "tokenizer.ggml.eom_token_id", &t->eom)) return false;

    /* ---- every token that ends a run: the file's keys, then the family's
     * names. A name is looked for among the normal tokens too, so that one
     * typed as text is refused and not passed over. */
    if (!add_stop(t, t->eos, TC_STOP_EOS, "tokenizer.ggml.eos_token_id") ||
        !add_stop(t, t->eot, TC_STOP_EOT, "tokenizer.ggml.eot_token_id") ||
        !add_stop(t, t->eom, TC_STOP_EOM, "tokenizer.ggml.eom_token_id")) return false;
    for (size_t i = 0; i < sizeof END_NAME / sizeof END_NAME[0]; i++) {
        int32_t id = tc_tok_special_id(t, END_NAME[i]);
        if (id < 0) id = find_bytes(t, (const unsigned char *)END_NAME[i], strlen(END_NAME[i]));
        if (!add_stop(t, id, TC_STOP_NAME, "an end token of the Llama-3 format")) return false;
    }
    uint64_t v;
    t->add_bos = gguf_get_u64(g, "tokenizer.ggml.add_bos_token", &v) ? (v != 0) : -1;
    return true;
}

/* ----------------------------------------------------------- stage 2: merge */

size_t tc_ref_bpe(const tc_tokenizer_t *t, const char *piece, size_t len, int32_t *ids)
{
    size_t n = len;
    for (size_t i = 0; i < len; i++) ids[i] = t->byte_id[(unsigned char)piece[i]];
    for (;;) {
        const tc_tok_merge_t *best = NULL;
        size_t at = 0;
        for (size_t i = 0; i + 1 < n; i++) {
            const tc_tok_merge_t *m = find_merge(t, ids[i], ids[i + 1]);
            if (m != NULL && (best == NULL || m->rank < best->rank)) { best = m; at = i; }
        }
        if (best == NULL) return n;
        ids[at] = best->id;
        for (size_t i = at + 1; i + 1 < n; i++) ids[i] = ids[i + 1];
        n--;
    }
}

/* The same, with the pairs in a heap keyed (rank, position). Symbols form a
 * linked list over the piece's bytes; a heap entry is stale when either of its
 * symbols has changed since it was pushed. A piece of n bytes starts with
 * n - 1 pairs and each of at most n - 1 joins adds two, so 3n entries bound
 * the heap. */
typedef struct { int32_t rank, at, left, right, id; } pair_t;
typedef struct { int32_t id, prev, next; } sym_t;

static bool pair_less(const pair_t *a, const pair_t *b)
{
    return a->rank != b->rank ? a->rank < b->rank : a->at < b->at;
}

static void heap_push(pair_t *h, size_t *n, pair_t p)
{
    size_t i = (*n)++;
    while (i > 0) {
        const size_t up = (i - 1) / 2;
        if (!pair_less(&p, &h[up])) break;
        h[i] = h[up];
        i = up;
    }
    h[i] = p;
}

static pair_t heap_pop(pair_t *h, size_t *n)
{
    const pair_t top = h[0], p = h[--(*n)];
    size_t i = 0;
    for (;;) {
        size_t c = 2 * i + 1;
        if (c >= *n) break;
        if (c + 1 < *n && pair_less(&h[c + 1], &h[c])) c++;
        if (!pair_less(&h[c], &p)) break;
        h[i] = h[c];
        i = c;
    }
    h[i] = p;
    return top;
}

static void push_pair(const tc_tokenizer_t *t, const sym_t *sy, int32_t at,
                      pair_t *h, size_t *n)
{
    if (at < 0 || sy[at].next < 0) return;
    const int32_t l = sy[at].id, r = sy[sy[at].next].id;
    const tc_tok_merge_t *m = find_merge(t, l, r);
    if (m != NULL) heap_push(h, n, (pair_t){ m->rank, at, l, r, m->id });
}

static tc_tok_status_t encode_piece(const tc_tokenizer_t *t, const unsigned char *s, size_t len,
                                    int32_t *out, size_t cap, size_t *n_out, arena_t *scratch)
{
    /* The whole piece is a token: that token, whether or not the merges reach
     * it. This is the family's own rule and the common case. */
    const int32_t whole = find_bytes(t, s, len);
    if (whole >= 0) {
        if (*n_out >= cap) return TC_TOK_NO_ROOM;
        out[(*n_out)++] = whole;
        return TC_TOK_OK;
    }
    if (len > INT32_MAX / 4) return TC_TOK_NO_SCRATCH;

    const size_t mark = arena_mark(scratch);
    sym_t  *sy = arena_alloc(scratch, len * sizeof *sy, _Alignof(sym_t));
    pair_t *h  = arena_alloc(scratch, 3 * len * sizeof *h, _Alignof(pair_t));
    if (sy == NULL || h == NULL) { arena_release(scratch, mark); return TC_TOK_NO_SCRATCH; }

    const int32_t n = (int32_t)len;
    for (int32_t i = 0; i < n; i++)
        sy[i] = (sym_t){ t->byte_id[s[i]], i - 1, i + 1 < n ? i + 1 : -1 };
    size_t nh = 0;
    for (int32_t i = 0; i + 1 < n; i++) push_pair(t, sy, i, h, &nh);

    while (nh > 0) {
        const pair_t p = heap_pop(h, &nh);
        /* A joined-away symbol has id -1, so it matches no entry. */
        if (sy[p.at].id != p.left || sy[p.at].next < 0 ||
            sy[sy[p.at].next].id != p.right) continue;
        const int32_t r = sy[p.at].next;
        sy[p.at].id   = p.id;
        sy[p.at].next = sy[r].next;
        if (sy[r].next >= 0) sy[sy[r].next].prev = p.at;
        sy[r].id = -1;
        push_pair(t, sy, sy[p.at].prev, h, &nh);
        push_pair(t, sy, p.at, h, &nh);
    }

    tc_tok_status_t st = TC_TOK_OK;
    for (int32_t i = 0; i >= 0; i = sy[i].next) {       /* symbol 0 never dies */
        if (*n_out >= cap) { st = TC_TOK_NO_ROOM; break; }
        out[(*n_out)++] = sy[i].id;
    }
    arena_release(scratch, mark);
    return st;
}

/* ----------------------------------------------------------------- encode */

/* Stage 3. What each byte of the text belongs to. */
#define RAW  (-1)                   /* text, still to be split and merged     */
#define REST (-2)                   /* inside a special token, after its start */

/* Give one special token every place its spelling occurs in text that is still
 * raw, left to right, never overlapping itself. An occurrence that reaches
 * into a token found earlier is not one. */
static void claim(const tc_tokenizer_t *t, int32_t id, const unsigned char *s, size_t len,
                  int32_t *own)
{
    const unsigned char *name = t->bytes + t->span[id].off;
    const size_t n = t->span[id].len;
    for (size_t i = 0; n <= len && i <= len - n;) {
        const unsigned char *hit = memchr(s + i, name[0], len - n - i + 1);
        if (hit == NULL) return;
        i = (size_t)(hit - s);
        bool free_run = memcmp(hit, name, n) == 0;
        for (size_t k = 0; free_run && k < n; k++) free_run = own[i + k] == RAW;
        if (!free_run) { i++; continue; }
        own[i] = id;
        for (size_t k = 1; k < n; k++) own[i + k] = REST;
        i += n;
    }
}

tc_tok_status_t tc_tok_encode(const tc_tokenizer_t *t, const char *text, size_t len,
                              bool parse_special, int32_t *out, size_t cap,
                              size_t *n_out, arena_t *scratch)
{
    const unsigned char *s = (const unsigned char *)text;
    *n_out = 0;
    for (size_t i = 0; i < len;) {
        uint32_t cp;
        const size_t l = utf8_get(s + i, len - i, &cp);
        if (l == 0) return TC_TOK_BAD_UTF8;
        i += l;
    }

    /* The cut, before anything else sees the text. One special token at a
     * time, longest spelling first. A user-defined token always takes part; a
     * control token only when the caller asked. A vocabulary without
     * user-defined tokens, read as plain text, has nothing to look for and
     * needs no map. */
    const size_t mark = arena_mark(scratch);
    int32_t *own = NULL;
    if (len > 0 && (parse_special ? t->n_special : t->n_user) > 0) {
        if (len > SIZE_MAX / sizeof *own ||
            (own = arena_alloc(scratch, len * sizeof *own, _Alignof(int32_t))) == NULL)
            return TC_TOK_NO_SCRATCH;
        for (size_t i = 0; i < len; i++) own[i] = RAW;
        for (int32_t k = 0; k < t->n_special; k++)
            if (parse_special || t->type[t->special[k]] == TC_TOK_USER)
                claim(t, t->special[k], s, len, own);
    }

    tc_tok_status_t st = TC_TOK_OK;
    size_t n = 0, i = 0;
    while (i < len && st == TC_TOK_OK) {
        if (own != NULL && own[i] != RAW) {
            if (n >= cap) { st = TC_TOK_NO_ROOM; break; }
            out[n++] = own[i];
            i += t->span[own[i]].len;
            continue;
        }
        /* A run of text between two special tokens is split and merged as if
         * it were the whole text: the pattern does not look past its ends. */
        size_t end = i;
        while (end < len && (own == NULL || own[end] == RAW)) end++;
        while (i < end && st == TC_TOK_OK) {
            const size_t l = tc_tok_next_piece(text + i, end - i);
            st = encode_piece(t, s + i, l, out, cap, &n, scratch);
            i += l;
        }
    }
    arena_release(scratch, mark);
    if (st != TC_TOK_OK) return st;
    *n_out = n;
    return TC_TOK_OK;
}

/* ----------------------------------------------------------------- lookups */

const char *tc_tok_unicode_version(void)
{
    return UC_TABLES_UNICODE;
}

const char *tc_tok_status_str(tc_tok_status_t s)
{
    switch (s) {
    case TC_TOK_OK:         return "ok";
    case TC_TOK_BAD_UTF8:   return "the text is not valid UTF-8";
    case TC_TOK_NO_ROOM:    return "more tokens than the output holds";
    case TC_TOK_NO_SCRATCH: return "scratch arena exhausted";
    }
    return "?";
}

const char *tc_tok_bytes(const tc_tokenizer_t *t, int32_t id, size_t *len)
{
    if (id < 0 || id >= t->n_vocab) { *len = 0; return NULL; }
    *len = t->span[id].len;
    return (const char *)t->bytes + t->span[id].off;
}

bool tc_tok_is_special(const tc_tokenizer_t *t, int32_t id)
{
    return id >= 0 && id < t->n_vocab && t->type[id] != TC_TOK_NORMAL;
}

uint32_t tc_tok_stop_why(const tc_tokenizer_t *t, int32_t id)
{
    for (int32_t i = 0; i < t->n_stop; i++)
        if (t->stop[i].id == id) return t->stop[i].why;
    return 0;
}

const char *tc_tok_stop_str(uint32_t why, char *buf, size_t cap)
{
    static const struct { uint32_t bit; const char *text; } WHY[] = {
        { TC_STOP_EOS, "the file's eos_token_id" }, { TC_STOP_EOT, "the file's eot_token_id" },
        { TC_STOP_EOM, "the file's eom_token_id" }, { TC_STOP_NAME, "a Llama-3 end token by name" },
    };
    size_t at = 0;
    if (cap > 0) buf[0] = '\0';
    for (size_t i = 0; i < sizeof WHY / sizeof WHY[0]; i++) {
        if ((why & WHY[i].bit) == 0 || at >= cap) continue;
        const int n = snprintf(buf + at, cap - at, "%s%s", at > 0 ? "; " : "", WHY[i].text);
        if (n > 0) at += (size_t)n;
    }
    return buf;
}

int32_t tc_tok_special_id(const tc_tokenizer_t *t, const char *name)
{
    const size_t n = strlen(name);
    for (int32_t i = 0; i < t->n_special; i++) {
        const tc_tok_span_t sp = t->span[t->special[i]];
        if (sp.len == n && memcmp(t->bytes + sp.off, name, n) == 0) return t->special[i];
    }
    return -1;
}
