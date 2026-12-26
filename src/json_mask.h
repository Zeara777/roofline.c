/* json_mask.h — constrain generation to one JSON object.
 *
 * A byte-level acceptor for RFC 8259 text whose top level is an object, and a
 * mask over the vocabulary built from it: a token is allowed when its bytes
 * keep the text a prefix of some valid object. Used on every step, the output
 * can only be valid JSON, whatever the model prefers.
 *
 * Valid is all it is. The grammar knows nothing of a schema, and as in the RFC
 * a key may repeat and a \u escape may name half a surrogate pair.
 *
 * Two limits are the engine's own, and both are here to stop a model that
 * loops: max_ws bounds the run of whitespace between tokens of the grammar, and
 * nesting stops at TC_JSON_MAX_DEPTH.
 */
#ifndef TC_JSON_MASK_H
#define TC_JSON_MASK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tokenizer.h"

#define TC_JSON_MAX_DEPTH 64

/* The whole state, a few words, so trying a token is a copy. */
typedef struct {
    uint64_t in_object;             /* bit d: is the container at depth d one */
    int      depth;                 /* open containers                        */
    int      max_ws, ws;            /* allowed, and in the current run        */
    uint8_t  st;                    /* json_mask.c's states                   */
    uint8_t  left;                  /* bytes the current element still needs  */
    uint8_t  lo, hi;                /* range of the next UTF-8 continuation   */
    const char *lit;                /* rest of true, false or null            */
    bool     key;                   /* the open string is a key               */
} tc_json_t;

/* max_ws < 0 leaves whitespace unbounded; 0 allows none outside strings. */
void tc_json_init(tc_json_t *j, int max_ws);

/* Append bytes. False, with *j unchanged, when no valid object starts with
 * what has been fed plus these bytes. */
bool tc_json_feed(tc_json_t *j, const char *bytes, size_t n);

/* The object is closed. Nothing more is accepted, not even whitespace. */
bool tc_json_done(const tc_json_t *j);

/* The fewest bytes that would finish the object from here; 0 when done. */
int  tc_json_min_close(const tc_json_t *j);

/* Fill allowed[t->n_vocab] with 0 or 1 and return how many are 1.
 *
 * `budget` is how many tokens may still be generated, this one included. A
 * token after which the object could no longer be finished within the budget is
 * forbidden, so a run that starts with a budget of at least 2 always ends in a
 * complete object. INT_MAX for no limit. This relies on every byte being a
 * token, which tc_tok_load checks.
 *
 * Special tokens are forbidden, except that a finished object allows the
 * tokens that end generation (t->stop) and nothing else. Every one of those is
 * a control token, which tc_tok_load checks, so none of them can be allowed
 * while the object is still open. */
int  tc_json_mask(const tc_json_t *j, const tc_tokenizer_t *t, int budget, uint8_t *allowed);

#endif /* TC_JSON_MASK_H */
