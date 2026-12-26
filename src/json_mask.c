#include "json_mask.h"

#include <string.h>

typedef enum {
    J_START,                        /* nothing yet: '{'                       */
    J_FIRST_KEY,                    /* after '{': a key or '}'                */
    J_KEY,                          /* after ',' in an object: a key          */
    J_COLON,
    J_VALUE,                        /* after ':' or ',' in an array           */
    J_FIRST_VALUE,                  /* after '[': a value or ']'              */
    J_AFTER,                        /* after a value: ',' or the closer       */
    J_STRING, J_ESCAPE, J_HEX, J_UTF8,
    J_LITERAL,
    J_MINUS, J_ZERO, J_INT,         /* a number so far: "-", "0", "12"        */
    J_DOT, J_FRAC,                  /* "1.", "1.5"                            */
    J_E, J_ESIGN, J_EXP,            /* "1e", "1e-", "1e-7"                    */
    J_DONE
} state_t;

void tc_json_init(tc_json_t *j, int max_ws)
{
    memset(j, 0, sizeof *j);
    j->max_ws = max_ws;
    j->st = J_START;
}

bool tc_json_done(const tc_json_t *j) { return j->st == J_DONE; }

static bool open_container(tc_json_t *j, bool object)
{
    if (j->depth == TC_JSON_MAX_DEPTH) return false;
    const uint64_t bit = (uint64_t)1 << j->depth++;
    if (object) j->in_object |= bit;
    else        j->in_object &= ~bit;
    j->st = object ? J_FIRST_KEY : J_FIRST_VALUE;
    return true;
}

static bool top_is_object(const tc_json_t *j)
{
    return (j->in_object >> (j->depth - 1)) & 1u;
}

static bool close_container(tc_json_t *j, unsigned char c)
{
    if (c != (top_is_object(j) ? '}' : ']')) return false;
    j->st = --j->depth == 0 ? J_DONE : J_AFTER;
    return true;
}

static bool open_string(tc_json_t *j, bool key)
{
    j->st = J_STRING;
    j->key = key;
    return true;
}

static bool open_value(tc_json_t *j, unsigned char c)
{
    switch (c) {
    case '{': return open_container(j, true);
    case '[': return open_container(j, false);
    case '"': return open_string(j, false);
    case 't': j->lit = "rue";  j->st = J_LITERAL; return true;
    case 'f': j->lit = "alse"; j->st = J_LITERAL; return true;
    case 'n': j->lit = "ull";  j->st = J_LITERAL; return true;
    case '-': j->st = J_MINUS; return true;
    case '0': j->st = J_ZERO;  return true;
    default:
        if (c < '1' || c > '9') return false;
        j->st = J_INT;
        return true;
    }
}

/* The first byte of a character in a string. Continuation bytes are then held
 * to the ranges that rule out overlong forms, surrogates and > U+10FFFF. */
static bool string_byte(tc_json_t *j, unsigned char c)
{
    if (c == '"') { j->st = j->key ? J_COLON : J_AFTER; return true; }
    if (c == '\\') { j->st = J_ESCAPE; return true; }
    if (c < 0x20) return false;
    if (c < 0x80) return true;
    if (c < 0xC2 || c > 0xF4) return false;
    j->left = c < 0xE0 ? 1 : c < 0xF0 ? 2 : 3;
    j->lo = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80;
    j->hi = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
    j->st = J_UTF8;
    return true;
}

static bool is_digit(unsigned char c) { return c >= '0' && c <= '9'; }

static bool step(tc_json_t *j, unsigned char c)
{
    switch ((state_t)j->st) {
    case J_STRING:
        return string_byte(j, c);
    case J_UTF8:
        if (c < j->lo || c > j->hi) return false;
        j->lo = 0x80;
        j->hi = 0xBF;
        if (--j->left == 0) j->st = J_STRING;
        return true;
    case J_ESCAPE:
        if (c == 'u') { j->st = J_HEX; j->left = 4; return true; }
        if (c == '\0' || strchr("\"\\/bfnrt", c) == NULL) return false;
        j->st = J_STRING;
        return true;
    case J_HEX:
        if (!is_digit(c) && !(c >= 'a' && c <= 'f') && !(c >= 'A' && c <= 'F')) return false;
        if (--j->left == 0) j->st = J_STRING;
        return true;
    case J_LITERAL:
        if (c != (unsigned char)*j->lit) return false;
        if (*++j->lit == '\0') j->st = J_AFTER;
        return true;

    /* Numbers. A digit that cannot continue one falls out as an error; anything
     * else ends the number where that is allowed, and is read as J_AFTER. */
    case J_MINUS:
        if (!is_digit(c)) return false;
        j->st = c == '0' ? J_ZERO : J_INT;
        return true;
    case J_INT:
        if (is_digit(c)) return true;
        /* fall through */
    case J_ZERO:
        if (c == '.') { j->st = J_DOT; return true; }
        if (c == 'e' || c == 'E') { j->st = J_E; return true; }
        break;
    case J_DOT:
        if (!is_digit(c)) return false;
        j->st = J_FRAC;
        return true;
    case J_FRAC:
        if (is_digit(c)) return true;
        if (c == 'e' || c == 'E') { j->st = J_E; return true; }
        break;
    case J_E:
        if (c == '+' || c == '-') { j->st = J_ESIGN; return true; }
        /* fall through */
    case J_ESIGN:
        if (!is_digit(c)) return false;
        j->st = J_EXP;
        return true;
    case J_EXP:
        if (is_digit(c)) return true;
        break;

    case J_DONE:
        return false;
    case J_START: case J_FIRST_KEY: case J_KEY: case J_COLON:
    case J_VALUE: case J_FIRST_VALUE: case J_AFTER:
        break;
    }

    /* Between elements. */
    if (j->st >= J_MINUS) j->st = J_AFTER;              /* the number has ended */
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        if (j->max_ws >= 0 && j->ws >= j->max_ws) return false;
        if (j->max_ws >= 0) j->ws++;
        return true;
    }
    j->ws = 0;
    switch ((state_t)j->st) {
    case J_START:       return c == '{' && open_container(j, true);
    case J_FIRST_KEY:   return c == '"' ? open_string(j, true) : close_container(j, c);
    case J_KEY:         return c == '"' && open_string(j, true);
    case J_COLON:       if (c != ':') return false; j->st = J_VALUE; return true;
    case J_FIRST_VALUE: if (c == ']') return close_container(j, c); return open_value(j, c);
    case J_VALUE:       return open_value(j, c);
    default:
        if (c == ',') { j->st = top_is_object(j) ? J_KEY : J_VALUE; return true; }
        return close_container(j, c);
    }
}

bool tc_json_feed(tc_json_t *j, const char *bytes, size_t n)
{
    tc_json_t t = *j;
    for (size_t i = 0; i < n; i++)
        if (!step(&t, (unsigned char)bytes[i])) return false;
    *j = t;
    return true;
}

int tc_json_min_close(const tc_json_t *j)
{
    const int string = j->key ? 3 : 1;                  /* the quote; a key's :0 */
    int n = 0;
    switch ((state_t)j->st) {
    case J_START:   return 2;                           /* {} */
    case J_DONE:    return 0;
    case J_KEY:     n = 4; break;                       /* "":0 */
    case J_COLON:   n = 2; break;                       /* :0 */
    case J_VALUE:   n = 1; break;                       /* 0 */
    case J_STRING:  n = string; break;
    case J_ESCAPE:  n = 1 + string; break;
    case J_HEX:
    case J_UTF8:    n = j->left + string; break;
    case J_LITERAL: n = (int)strlen(j->lit); break;
    case J_MINUS: case J_DOT: case J_E: case J_ESIGN: n = 1; break;     /* a digit */
    case J_FIRST_KEY: case J_FIRST_VALUE: case J_AFTER:
    case J_ZERO: case J_INT: case J_FRAC: case J_EXP: break;
    }
    return n + j->depth;                                /* and every closer */
}

int tc_json_mask(const tc_json_t *j, const tc_tokenizer_t *t, int budget, uint8_t *allowed)
{
    int count = 0;
    const bool done = tc_json_done(j);
    for (int32_t id = 0; id < t->n_vocab; id++) {
        if (done || tc_tok_is_special(t, id)) {
            allowed[id] = done && tc_tok_stop_why(t, id) != 0;
        } else {
            size_t n;
            const char *b = tc_tok_bytes(t, id, &n);
            tc_json_t next = *j;
            allowed[id] = tc_json_feed(&next, b, n) && tc_json_min_close(&next) < budget;
        }
        count += allowed[id];
    }
    return count;
}
