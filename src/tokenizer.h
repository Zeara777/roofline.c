/* tokenizer.h — byte-level BPE for the Llama-3 family, read from the GGUF.
 *
 * Text in, token ids out, and back. Three stages, and each one is checkable on
 * its own (tests/test_tokenizer.c):
 *
 *   1. split    the text is cut into pieces by the "llama-bpe" pattern:
 *
 *        (?i:'s|'t|'re|'ve|'m|'ll|'d)      a contraction suffix
 *        |[^\r\n\p{L}\p{N}]?\p{L}+         letters, one leading other allowed
 *        |\p{N}{1,3}                       digits, at most three at a time
 *        | ?[^\s\p{L}\p{N}]+[\r\n]*        everything else, a leading space
 *        |\s*[\r\n]+                       whitespace up to its last newline
 *        |\s+(?!\S)                        whitespace, less its last character
 *        |\s+                              what is left
 *
 *      POSIX regex has no \p{L}, so the pattern is hand-written over the range
 *      tables in unicode_tables.h. Those are the classes of Unicode 15.0.0,
 *      and that version is part of this tokenizer's definition. It is the
 *      version the tokenizer of the Llama 3 and 3.1 models classed by when
 *      their training text was cut into pieces (tiktoken, on the Rust regex
 *      crate as it was from late 2022 to mid 2024). MEASURED 2026-12-26 on
 *      tiktoken 0.4.0, the release the reference code of Llama 3 pins: asked
 *      for the class of every code point, it gives this table, with no
 *      difference (tools/measure_tiktoken_classes.py; not part of make). For
 *      its other releases of that time it is DERIVED from sources and release
 *      dates, which tools/gen_unicode_tables.py lists. A code point assigned
 *      after 15.0.0 is of no class here, not a letter and not a number,
 *      whatever a later Unicode made of it. The table does not move when a
 *      package or another engine does; tc_tok_unicode_version() names the
 *      version, and test_tokenizer holds every code point to it.
 *
 *      \s is Unicode's White_Space, the same 25 code points in every version
 *      from 13.0 to 18.0: U+001C to U+001F, which Python's str.isspace()
 *      accepts, are not in it.
 *
 *      Other engines class by other versions, and each splits a text that
 *      holds a code point assigned in between differently from this one:
 *
 *        Unicode 15.1.0     622 letters more (U+2EBF0 to U+2EE5D)
 *        Unicode 16.0.0   4,924 letters and 80 numbers more
 *        Unicode 17.0.0   9,568 letters and 93 numbers more
 *
 *      llama.cpp is the first row: MEASURED 2026-12-25 against a llama.cpp
 *      server build, those 622 ideographs are letters there and of no class
 *      here, and no other code point is classed differently. The vocabulary
 *      of Llama 3.1 has no token with a code point newer than Unicode 7.0, so
 *      such a character is always encoded as its bytes; its class decides
 *      only which neighbours share a piece with it.
 *
 *   2. merge    each piece starts as its bytes, and the adjacent pair with the
 *      lowest rank in the file's merge list is joined, leftmost first, until
 *      no pair is in the list.
 *
 *   3. specials before the split, the text is cut at special tokens, and each
 *      run of text between two of them is split and merged alone. Which tokens
 *      are looked for depends on the type the file gives them:
 *
 *        type              asked for control tokens     plain text
 *        1 normal          never looked for: stages 1 and 2 make them
 *        3 control         found                        NOT found
 *        4 user defined    found                        found
 *        0, 2 unknown, 5 unused, 6 byte, any other: the file is refused
 *
 *      A control token such as <|eot_id|> is found only when the caller asks.
 *      Text from outside is encoded with parse_special = false, and then no
 *      spelling of it can produce a control token: it is not looked for, and
 *      it is not in the table stage 2 reads.
 *
 *      A user-defined token CAN be spelled by text from outside, in either
 *      mode. That is what the format means by user defined: a string the
 *      model's author added to the vocabulary to be written in text. A file
 *      that marks a token type 4 has said that anyone may write it.
 *
 *      When spellings overlap, the longest is looked for first, over the whole
 *      text: each special token in turn, longest first, takes every place it
 *      occurs in text not yet taken, left to right. So a longer token further
 *      on wins over a shorter one that starts earlier. Among equal lengths the
 *      lower id goes first.
 *
 *      This is the rule of llama.cpp, the engine the format comes from
 *      (src/llama-vocab.cpp, tokenizer_st_partition, as its master branch had
 *      it on 2026-12-25), with these differences, all stated rather than
 *      hidden:
 *
 *      - Equal lengths. That engine sorts by length with a sort that does not
 *        keep ties in order, so which of two overlapping special tokens of the
 *        same length it prefers is not defined by its source. Here it is the
 *        lower id.
 *      - Whitespace beside a token is never removed. That engine strips it on
 *        one side of some special tokens, and decides which from the model's
 *        name or architecture string, not from anything the file says about
 *        the token (a name containing "phi-3", "phi3" or "modern-bert"; the
 *        architectures "aion", "nomic-bert-moe", "jina-bert-v3"; four named
 *        pre-tokenizers, none of them llama-bpe). The families that rule is
 *        for have another tokenizer model or pre-tokenizer and are refused
 *        here already. A llama-bpe file that merely carries such a name would
 *        be read differently by the two engines, and nothing here says so at
 *        load: this engine reads no behaviour out of a name.
 *      - That engine looks every split piece up among ALL tokens, so plain
 *        text whose piece is exactly a control token's spelling becomes that
 *        token there (possible only for a spelling the split leaves whole, as
 *        "<|>" would be; not for <|eot_id|>). Here it cannot.
 *      - Types 2, 5 and 6 are refused here. There, an unknown token is treated
 *        as a control token, and unused and byte tokens are never looked for.
 *
 * The end of generation. A model says it is done by producing a token, and a
 * family can have several: Llama 3.1 ends a text, a turn and a message with
 * three different ones. Stopping at one of them only runs past the others to
 * the token limit. t->stop holds every token that ends a run, each with the
 * reason it is there:
 *
 *   by key    tokenizer.ggml.eos_token_id, eot_token_id and eom_token_id, each
 *             when the file has it
 *   by name   a token spelled <|end_of_text|>, <|eot_id|> or <|eom_id|>
 *
 * The keys are the file's own word. The names are a rule of this code, so here
 * is all of it. They are the three end tokens of the Llama 3 and 3.1 prompt
 * format as its authors publish it, the one family this tokenizer accepts
 * (llama-bpe). They are needed because a converted file names only one end
 * token in a key: the Llama-3.1-8B file this was checked on has eos_token_id =
 * <|eot_id|> and neither of the other keys, so by its keys alone a run would
 * pass <|eom_id|> and <|end_of_text|>. No other name is matched. llama.cpp
 * matches about 25 names of many families and also ends at a file's
 * fill-in-the-middle pad, repo and separator tokens; a llama-bpe file that
 * relies on one of those without naming it in a key ends there and not here.
 *
 * Every end token must be a control token (type 3). A file that names another
 * kind in one of the keys, or types one of the three names otherwise, is
 * refused: an end token that plain text can spell, or that the merges can
 * produce, is not something to run and hope. So the promise about control
 * tokens covers them: text from outside cannot spell the end of a run.
 *
 * A caller should not take any of this on trust. tc-generate prints the set
 * and each reason before it generates anything.
 *
 * Nothing about the vocabulary is assumed. Tokens, types, merges and the
 * pre-tokenizer's name come from the file, and a file is refused, with a
 * reason, when a key is missing, when it names another pre-tokenizer, or when
 * its vocabulary cannot do what stage 2 needs: a byte without a token, a merge
 * whose parts or result are not tokens, a token or merge listed twice.
 */
#ifndef TC_TOKENIZER_H
#define TC_TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "arena.h"
#include "gguf.h"

/* Token types as the file stores them (tokenizer.ggml.token_type). The format
 * defines six: 1 normal, 2 unknown, 3 control, 4 user defined, 5 unused,
 * 6 byte. A file with a token of any type but these three is refused. */
#define TC_TOK_NORMAL  1
#define TC_TOK_CONTROL 3
#define TC_TOK_USER    4

/* Why a token ends generation; a token can have several reasons. */
#define TC_STOP_EOS  1u             /* the file's tokenizer.ggml.eos_token_id */
#define TC_STOP_EOT  2u             /* the file's tokenizer.ggml.eot_token_id */
#define TC_STOP_EOM  4u             /* the file's tokenizer.ggml.eom_token_id */
#define TC_STOP_NAME 8u             /* one of the family's three names        */
#define TC_TOK_MAX_STOP 6           /* three keys and three names             */

typedef struct { int32_t id; uint32_t why; } tc_tok_stop_t;
typedef struct { uint32_t off, len; } tc_tok_span_t;
typedef struct { int32_t left, right, rank, id; } tc_tok_merge_t;  /* id < 0: empty */

typedef struct {
    int32_t        n_vocab, n_merges;
    unsigned char *bytes;           /* every token's raw bytes, concatenated  */
    tc_tok_span_t *span;            /* [n_vocab] into bytes                   */
    int32_t       *type;            /* [n_vocab]                              */
    int32_t        byte_id[256];    /* the token that is exactly this byte    */

    int32_t       *by_bytes;        /* open addressing: normal tokens; -1     */
    uint32_t       by_bytes_mask;
    tc_tok_merge_t *merges;         /* open addressing on (left, right)       */
    uint32_t       merges_mask;
    int32_t       *special;         /* control + user tokens, longest first   */
    int32_t        n_special;
    int32_t        n_user;          /* how many of them are user defined      */

    int32_t        bos, eos;        /* -1 when the file names none            */
    int32_t        eot, eom;        /* end of turn, end of message: the same  */
    tc_tok_stop_t  stop[TC_TOK_MAX_STOP];   /* every end token, by id         */
    int32_t        n_stop;          /* 0: nothing but a limit ends a run      */
    int            add_bos;         /* the file's own flag; -1 when absent    */
    char           err[256];
} tc_tokenizer_t;

/* Build the tables from an open file. Everything is allocated from `a` and
 * copied out of the mapping, so the tokenizer does not need `g` afterwards.
 * False with a reason in t->err. */
bool tc_tok_load(tc_tokenizer_t *t, const gguf_t *g, arena_t *a);

typedef enum {
    TC_TOK_OK = 0,
    TC_TOK_BAD_UTF8,                /* the pattern is defined on code points  */
    TC_TOK_NO_ROOM,                 /* `cap` ids were not enough              */
    TC_TOK_NO_SCRATCH
} tc_tok_status_t;

const char *tc_tok_status_str(tc_tok_status_t s);

/* Encode `len` bytes of UTF-8. A token is at least one byte, so cap = len is
 * always enough. No BOS is added: whether one belongs there is the caller's
 * decision, and t->add_bos says what the file has to say about it. On failure
 * *n_out is 0 and out's contents are unspecified.
 *
 * parse_special = true also finds control tokens in the text; user-defined
 * tokens are found either way (stage 3 above). Text that did not come from the
 * caller itself is encoded with false. */
tc_tok_status_t tc_tok_encode(const tc_tokenizer_t *t, const char *text, size_t len,
                              bool parse_special, int32_t *out, size_t cap,
                              size_t *n_out, arena_t *scratch);

/* The raw bytes of one token, not NUL-terminated and not necessarily whole
 * UTF-8 characters. NULL with *len = 0 for an id outside the vocabulary. */
const char *tc_tok_bytes(const tc_tokenizer_t *t, int32_t id, size_t *len);
bool        tc_tok_is_special(const tc_tokenizer_t *t, int32_t id);

/* The id of a special token by its exact spelling, or -1. */
int32_t     tc_tok_special_id(const tc_tokenizer_t *t, const char *name);

/* Does this token end generation? The TC_STOP_* reasons, or 0 when it does not
 * (and for an id outside the vocabulary). */
uint32_t    tc_tok_stop_why(const tc_tokenizer_t *t, int32_t id);

/* The reasons in words, into buf; returns buf. All four together are 102
 * characters; a shorter buffer gets them cut, never overrun. */
const char *tc_tok_stop_str(uint32_t why, char *buf, size_t cap);

/* The Unicode version of the split's classes, "15.0.0": a constant of this
 * tokenizer (stage 1 above), the same for every file it reads. */
const char *tc_tok_unicode_version(void);

/* Stage 1 alone: the length in bytes of the first piece of the text, 0 when
 * len is 0. The text must be valid UTF-8; tc_tok_encode checks that first. */
size_t tc_tok_next_piece(const char *text, size_t len);

/* Stage 2 alone, as its definition: scan every adjacent pair, join the one of
 * lowest rank (leftmost on a tie), repeat. Quadratic, never optimized. `ids`
 * must hold len entries; returns how many are used. tc_tok_encode does the
 * same with a heap and is gated against this. */
size_t tc_ref_bpe(const tc_tokenizer_t *t, const char *piece, size_t len, int32_t *ids);

#endif /* TC_TOKENIZER_H */
