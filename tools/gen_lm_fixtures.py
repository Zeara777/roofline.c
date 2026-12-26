#!/usr/bin/env python3
"""Fixtures for the language-model half of the engine.

    .venv/bin/python tools/gen_lm_fixtures.py tokenizer
    .venv/bin/python tools/gen_lm_fixtures.py tokenizer-real MODEL.gguf
    .venv/bin/python tools/gen_lm_fixtures.py lm
    .venv/bin/python tools/gen_lm_fixtures.py json

No download and no network. `tokenizer` trains a tiny byte-level BPE vocabulary
on the text below and writes tests/fixtures/tokenizer.gguf. `tokenizer-real`
reads the vocabulary of a Llama-3 GGUF in place and writes only texts and the
token ids expected for them, to tests/fixtures/tokenizer_real.gguf; no part of
the vocabulary is copied.

Where the expected ids come from. Neither the C code nor a port of it:

  the split   the published llama-bpe pattern, run by the `regex` package on
              the text as Unicode 15.0.0 reads it (UNICODE_VERSION below)
  the merges  the merge loop of open_clip's SimpleTokenizer (OpenAI's code)
  the bytes   the byte alphabet of the same file
  specials    the rule llama.cpp publishes (src/llama-vocab.cpp,
              tokenizer_st_partition), written down in RefTokenizer.partition

What is written here is the glue between them. That makes this an independent
check of each stage, and not a comparison with a reference Llama tokenizer:
none is available offline. The rule for special tokens was read from another
engine's source and written here as a list of fragments that is split again and
again; the C code marks bytes of the text instead. Until 2026-12-25 this file
and the C code shared one older rule (special tokens only on request), which is
why the gate could not see that user-defined tokens were being missed.

tokenizer.gguf also carries the classes themselves, asked of the `regex`
package one code point at a time: \\p{L}, \\p{N}, \\s, and what the
case-insensitive contraction suffixes match. tests/test_tokenizer.c holds the
engine's table (src/unicode_tables.h) to them on every code point.

The classes are those of one Unicode version, 15.0.0, which is the tokenizer's
definition; the package carries a newer one. Both this file and the table's
generator (tools/gen_unicode_tables.py) start from the package and leave out
what 15.0.0 had not assigned, and they learn what that is from two places: the
table's generator from a list taken from the public DerivedAge.txt, this file
from the character database of the Python that runs it, which is Unicode
15.0.0 in Python 3.12 and is refused when it is another. This file reads
neither the table nor that list, so the fixture cannot inherit a fault of
either, and test_tokenizer comparing the two on every code point is a check of
both. (--age-from-list gives that up, on a Python with another database: the
fixture then records it and the test prints it.)

`lm` writes two tiny random-weight models (lm.gguf, lm_tied.gguf) and what they
should compute (lm_ref.gguf). The reference forward below is plain torch in
float64. Its attention, RMS norm and SiLU are torch's own functions and its
rotation is checked against timm's, but the wiring of the block was written
here, from the same reading of the architecture as the C code. It catches a
kernel or indexing bug. It cannot catch a shared misreading of the format; only
another engine running the same file could.

`json` writes byte strings, most of them one small edit away from valid JSON,
each with the verdict of Python's json module (json.gguf).
"""
import argparse
import mmap
import os
import random
import struct
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import gguf_writer as gw  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
SEED = 20261225
GGML_I32 = 26

PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
           r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

# The Unicode version of every expected split, id and class written here: the
# tokenizer's definition. tools/gen_unicode_tables.py has the constant of the
# same name and the reason for this version (it is the Unicode version of the
# tokenizer the models were trained with). It is written a second time here,
# and not imported, so that changing one of the two alone fails the tests.
UNICODE_VERSION = "15.0.0"
AGE_FROM_LIST = False           # --age-from-list
# What stands in for a code point Unicode 15.0.0 had not assigned when the
# pattern is run: a private-use code point, which is no letter, no number and
# no whitespace in any version, and never will be.
NO_CLASS = 0xE000


@lru_cache(maxsize=None)
def package_classes():
    """The pattern's three classes as the `regex` package has them, whole (its
    own Unicode version), asked for every code point. A surrogate is in none."""
    import regex
    out = {}
    for name, p in (("letter", r"\p{L}"), ("number", r"\p{N}"), ("space", r"\s")):
        r = regex.compile(p)
        out[name] = [c for c in range(0x110000) if r.fullmatch(chr(c))]
    assert not any(NO_CLASS in v for v in out.values())
    return out


@lru_cache(maxsize=None)
def assigned():
    """One byte per code point, 1 when Unicode UNICODE_VERSION had assigned it,
    and where that was learned. From this Python's own character database; the
    table's generator learns it from a list. See the top of this file."""
    if AGE_FROM_LIST:
        import gen_unicode_tables as gt
        assert gt.UNICODE_VERSION == UNICODE_VERSION, gt.UNICODE_VERSION
        gone = gt.later(UNICODE_VERSION)
        return (bytes(c not in gone for c in range(0x110000)),
                "the list of tools/gen_unicode_tables.py (NOT a second source)")
    if unicodedata.unidata_version != UNICODE_VERSION:
        sys.exit(f"ABORT: the tokenizer fixtures are Unicode {UNICODE_VERSION}, and this Python's "
                 f"character database is {unicodedata.unidata_version}.\n"
                 f"  It is the second source for what {UNICODE_VERSION} had assigned, so it has to "
                 f"be that version: Python 3.12.\n"
                 f"  --age-from-list takes the list of tools/gen_unicode_tables.py instead. The "
                 f"table and the fixture then\n  share that list and the tests no longer check "
                 f"it; run gen_unicode_tables.py --verify-ucd in its place.")
    return (bytes(unicodedata.category(chr(c)) != "Cn" for c in range(0x110000)),
            f"unicodedata {unicodedata.unidata_version}")


def unicode_classes():
    """The classes of Unicode UNICODE_VERSION: the package's, less every code
    point that version had not assigned."""
    known, _ = assigned()
    return {name: [c for c in cps if known[c]] for name, cps in package_classes().items()}


class Writer(gw.GGUFWriter):
    """The repo's writer plus the two 32-bit integer forms a tokenizer needs."""

    def add_i32_array(self, key, vals):
        self.kv.append((key, struct.pack("<IIQ", gw.T_ARRAY, gw.T_INT32, len(vals))
                        + struct.pack(f"<{len(vals)}i", *vals)))

    def add_i32(self, name, vals):
        self.tensors.append((name, np.ascontiguousarray(vals, dtype="<i4"), GGML_I32))

    def add_bytes(self, name, data):
        self.add_tensor(name, np.frombuffer(data, dtype=np.uint8), "u8")


# ---------------------------------------------------------------- the reference

class RefTokenizer:
    def __init__(self, tokens, types, merges):
        import regex
        from open_clip.tokenizer import SimpleTokenizer, bytes_to_unicode
        self.pat = regex.compile(PATTERN)
        self.enc = bytes_to_unicode()
        # Every code point the package calls a letter or a number and Unicode
        # UNICODE_VERSION had not assigned. split() shows the pattern a code
        # point of no class in its place.
        known, _ = assigned()
        whole = package_classes()
        self.later = {c: NO_CLASS for c in whole["letter"] + whole["number"] if not known[c]}
        # GGUF's token types: 1 normal, 2 unknown, 3 control, 4 user defined,
        # 5 unused, 6 byte. The engine refuses 2, 5 and 6, so no expected ids
        # exist for them.
        assert set(types) <= {1, 3, 4}, sorted(set(types))
        self.vocab = {t: i for i, (t, ty) in enumerate(zip(tokens, types)) if ty == 1}
        # The order special tokens are looked for: longest spelling first, in
        # bytes. llama.cpp sorts by length alone, with a sort that does not
        # keep equal lengths in order; the lower id first is the engine's
        # choice for that case, and the fixture says so where it has one.
        self.special = sorted(((t, i, ty) for i, (t, ty) in enumerate(zip(tokens, types))
                               if ty != 1), key=lambda s: (-len(s[0].encode("utf-8")), s[1]))

        # open_clip's loop marks the end of a word on its last symbol. Giving
        # every merge a marked twin half a rank later makes the marker inert:
        # unmarked occurrences join first, the marked one directly after, and
        # both before the next merge.
        ranks = {}
        for r, m in enumerate(merges):
            a, b = m.split(" ")
            ranks[(a, b)] = float(r)
            ranks[(a, b + "</w>")] = r + 0.5

        class Loop:                     # the attributes SimpleTokenizer.bpe reads
            pass
        self.loop = Loop()
        self.loop.bpe_ranks, self.loop.cache = ranks, {}
        self.bpe = SimpleTokenizer.bpe

    def split(self, text):
        """The pieces of the text. The pattern is the published one, unchanged,
        and it is run on the text as Unicode UNICODE_VERSION reads it: one code
        point for one, so the pieces are cut out of the text itself at the same
        places."""
        seen = text.translate(self.later)
        assert len(seen) == len(text)
        pieces, at = [], 0
        for p in self.pat.findall(seen):
            pieces.append(text[at:at + len(p)])
            at += len(p)
        assert at == len(text) and "".join(pieces) == text
        return pieces

    def by_id(self, piece):
        """The same merges read from the ids alone: join the pair whose result
        has the lowest id. A Llama vocabulary is in rank order, so this uses the
        merge list not at all, and must agree with it."""
        w = list(piece)
        while True:
            c = [(self.vocab.get(w[i] + w[i + 1], 1 << 30), i) for i in range(len(w) - 1)]
            if not c or min(c)[0] == 1 << 30:
                return [self.vocab[s] for s in w]
            i = min(c)[1]
            w[i:i + 2] = [w[i] + w[i + 1]]

    def partition(self, text, special):
        """The text as a list of fragments: a str is text still to be encoded,
        an int is a token. One special token at a time, in the order above,
        every fragment that is still text is cut at each place the token's
        spelling occurs in it, left to right. A user-defined token (type 4)
        takes part always: that is what the type means. A control token (type
        3) takes part only when the caller asks. No whitespace is removed on
        either side of a token."""
        parts = [text] if text else []
        for name, tid, ty in self.special:
            if ty == 3 and not special:
                continue
            cut = []
            for p in parts:
                if isinstance(p, int):
                    cut.append(p)
                    continue
                for k, rest in enumerate(p.split(name)):    # never overlapping
                    if k:
                        cut.append(tid)
                    if rest:
                        cut.append(rest)
            parts = cut
        return parts

    def encode(self, text, special=False):
        out = []
        for part in self.partition(text, special):
            if isinstance(part, int):
                out.append(part)
            else:
                out += self.encode_text(part)
        return out

    def encode_text(self, text):
        out = []
        for p in self.split(text):
            s = "".join(self.enc[b] for b in p.encode("utf-8"))
            if s in self.vocab:
                out.append(self.vocab[s])
                continue
            assert "</w>" not in s
            got = [self.vocab[x] for x in
                   self.bpe(self.loop, s).replace("</w>", "").split(" ")]
            assert got == self.by_id(s), (p, got, self.by_id(s))
            out += got
        return out


# ---------------------------------------------------------------------- texts

CORPUS = """The reef is quiet in the morning. The light comes in low, and the water is
clear enough to count the fish. There are 12 of them, then 120, then 1024.
{"name": "reef", "depth": 12, "clear": true, "fish": [1, 2, 3], "note": null}
{"name": "wall", "depth": 40, "clear": false, "fish": [], "note": "the current is strong"}
for (int i = 0; i < n; i++) { sum += x[i] * w[i]; }
It's what they'd call a good day; we've seen better, and we'll see worse. I'm sure.
The engine reads the weights once per token, and the memory is the limit.
"""

TEXTS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "It's what they'd say; WE'LL see, I'M sure you've DON'T",
    "'s 't're'ving 'LLama 'x '",
    "1 12 123 1234 12345 3.14159 1,000,000 2026-12-25",
    "a  b   c    d\te\t\tf",
    "line one\nline two\n\n\nline five\r\nwindows\r\n\r\n  indented\n    more   ",
    "   leading and trailing   ",
    " \n \n x", "\n", " ", "   ", "\t \n\t ", "x\n ", "!!!\n\n\n!?",
    '{"cmd": "open", "args": ["a b", 3, -1.5e-3, true, null], "k": {"\\u00e9": "\\n"}}',
    "for (int i = 0; i < n; i++) { sum += x[i] * w[i]; }  // done",
    "def f(x):\n\treturn x ** 2  # square\n",
    "caf\u00e9 na\u00efve Stra\u00dfe \u0141\u00f3d\u017a \u00c5ngstr\u00f6m e\u0301",
    "\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac \u0420\u0443\u0441\u0441\u043a\u0438\u0439 \u05e2\u05d1\u05e8\u05d9\u05ea \u0627\u0644\u0639\u0631\u0628\u064a\u0629",
    "\u4e2d\u6587\u5206\u8bcd\u6d4b\u8bd5\u3002\u65e5\u672c\u8a9e\u306e\u30c6\u30b9\u30c8 \ud55c\uad6d\uc5b4",
    "\u0939\u093f\u0928\u094d\u0926\u0940 \u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22 \u0661\u0662\u0663\u0664 \u2167 \u00bd\u00b2",
    "\U0001f600\U0001f44d\U0001f3fd \U0001f468\u200d\U0001f469\u200d\U0001f467 \u2764\ufe0f",
    "\u00a0nbsp\u2003em\u3000ideographic\u2028ls",
    "'\u017f'\u017fo long s", "a" * 40, "ab" * 50, " " * 90 + "x", "=" * 70 + "\n",
    "internationalization antidisestablishmentarianism pneumonoultramicroscopic",
    "https://example.com/a/b?c=d&e=f#g user@example.com C:\\dir\\file.txt",
    # U+001C..U+001F: whitespace to str.isspace(), not to \s
    "a\x1cb \x1c \x1d\x1e\x1f!\x1c\n\x1c\t\x1f  \x1e x", "!\x1c", "\x1c\t", "  \x1c",
    "\x1f\n\n\x1f", "1\x1d2\x1e's\x1f",
    # letters of Unicode 14.0 and 15.0; then code points that 15.1 to 17.0
    # made letters, which are of no class here
    "x\u0870\u0887y \U00031350\U000323af \ua7c0\ua7c1 \U00010570\U00011f04",
    "\u088f \u1c89\u1c8a \U0002ebf0\U000323b0\U00033479 \U00013460 q\ua7cb\U00010d4a",
    # digits of the same two groups: the first split after the third in a row,
    # the second are of no class and stay in one piece
    "1\U00011f50\U00011f51 \U00016ac0\U0001d2c0\U0001e4f0\U0001e4f1 x\U00011f59",
    "\U00010d40\U00010d41\U00010d42\U00010d43 9\U0001e5f1 \U00016ff4\U0001ccf0'd",
    # either side of the definition: the last letter 15.0 assigned and the
    # first that 15.1 did; a digit of 15.0 and one of 16.0, each after a digit
    "a\U000323af\U0002ebf0b", "\U0002ebf0\U0002ee5d's", "12\U0001e4f0\U0001e4f1", "12\U00010d40\U00010d41",
    "'\u212a '\u212aelvin \u017f '\u0131",          # Kelvin sign and dotless i: no suffix
]

# Code points whose class is not the same in every Unicode version or by every
# definition of whitespace, in fixed lists so that the texts do not depend on
# the Python that writes them. The first row of each pair is in Unicode 14.0 or
# 15.0 and has its class here. The second is in 15.1 to 17.0: a letter or a
# number to the package and to an engine with newer tables, and of no class in
# Unicode 15.0.0, so of none here. None is in 13.0.
EDGE_LETTERS = [0x0870, 0x0887, 0x08C8, 0x9FFD, 0xA7C0, 0x10570, 0x11F04, 0x16A70, 0x1E030,
                0x31350, 0x323AF]
LATER_LETTERS = [0x088F, 0x1C89, 0xA7CB, 0x105C0, 0x10D4A, 0x11380, 0x13460, 0x16D40, 0x2EBF0,
                 0x323B0, 0x33479]
EDGE_NUMBERS = [0x11F50, 0x16AC0, 0x1D2C0, 0x1E4F0]
LATER_NUMBERS = [0x10D40, 0x116D0, 0x11BF0, 0x16FF4, 0x1CCF0, 0x1E5F1]
EDGE_OTHER = [0x1C, 0x1D, 0x1E, 0x1F]       # information separators: not \s


def contraction_suffixes(cls):
    """What follows the apostrophe in the pattern's first alternative, which is
    case-insensitive: every code point X with 'X a match, and every pair with
    'XY a match where one of the two is an ASCII letter of 're, 've or 'll."""
    import regex
    first = PATTERN.split(")|")[0] + ")"
    assert first == "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r = regex.compile(first)
    every = [chr(c) for c in range(0x110000)]
    one = [ord(x) for x in every if r.fullmatch("'" + x)]
    two = {(ord(x), ord(y)) for y in "eElL" for x in every if r.fullmatch("'" + x + y)}
    two |= {(ord(x), ord(y)) for x in "rRvVlL" for y in every if r.fullmatch("'" + x + y)}
    letters = set(cls["letter"])
    assert letters.issuperset(one) and all(x in letters and y in letters for x, y in two)
    return one, sorted(two)


def add_version(w):
    """Which Unicode version the expected values are, and how it was made."""
    import regex
    w.add_string("fixtures.regex_version", regex.__version__)
    w.add_string("fixtures.unicode_version", UNICODE_VERSION)
    w.add_string("fixtures.unicode_source", assigned()[1])


def add_classes(w, cls):
    import regex
    for name, cps in cls.items():
        flat = []
        for c in cps:
            if flat and flat[-1] == c - 1:
                flat[-1] = c
            else:
                flat += [c, c]
        w.add_i32(f"classes.{name}", flat)
    one, two = contraction_suffixes(cls)
    w.add_i32("classes.suffix1", one)
    w.add_i32("classes.suffix2", [c for pair in two for c in pair])
    print(f"  classes of Unicode {UNICODE_VERSION} (regex {regex.__version__}, less what "
          f"{assigned()[1]} has not assigned): "
          + ", ".join(f"{len(v)} {k}" for k, v in cls.items())
          + f"; {len(one)} one-letter and {len(two)} two-letter contraction suffixes")


def random_texts(rng, count):
    """Strings dense in class changes. The pools are the classes as the `regex`
    package has them, whole: every code point that is a letter or a number in
    any Unicode version up to the package's, so about one in fifteen of the
    letters drawn is of no class in Unicode 15.0.0. Then the code points whose class
    depends on the Unicode version or on the definition of whitespace."""
    cls, now = package_classes(), unicode_classes()
    for name, edge, late in (("letter", EDGE_LETTERS, LATER_LETTERS),
                             ("number", EDGE_NUMBERS, LATER_NUMBERS)):
        assert set(edge) <= set(now[name]), name
        assert set(late) <= set(cls[name]) and not set(late) & set(now[name]), name
    seen = set(cls["letter"]) | set(cls["number"]) | set(cls["space"])
    assert not seen & set(EDGE_OTHER)
    other = [c for c in range(0x21, 0x3000) if c not in seen] + list(range(0x1F300, 0x1F600))
    pools = [cls["letter"], cls["number"], cls["space"], other,
             [ord(c) for c in "abcSTRtdmLlvVeE"], [ord(c) for c in "0123456789"],
             [0x20], [0x0A, 0x0D], [0x27], [0x20, 0x09, 0x0A], [ord(c) for c in ".,;{}[]\"-"],
             EDGE_LETTERS + LATER_LETTERS, EDGE_NUMBERS + LATER_NUMBERS, EDGE_OTHER]
    return ["".join(chr(rng.choice(rng.choice(pools))) for _ in range(rng.randint(1, 24)))
            for _ in range(count)]


# Texts with special tokens in them, encoded twice: as a caller who asks for
# control tokens gets them, and as text from outside is read. The fixture's
# vocabulary has three control tokens and two user-defined ones, <mark> and
# <mark>+, one a prefix of the other.
SPECIAL_TEXTS = [
    "<|begin_of_text|>Hello<|eot_id|>", "<mark>+<mark> +<mark>++", "a<|eot_id|",
    "<|eot_id|><|eot_id|>\n\n<|end_of_text|> <mark>", "  <mark>  x", "",
    # a user-defined token alone, at the start, at the end
    "<mark>", "<mark>+", "<mark>the reef", "the reef<mark>", "<mark>+the reef", "the reef<mark>+",
    # two in a row
    "<mark><mark>", "<mark><mark>+", "<mark>+<mark>+", "<mark>+<mark>", "<mark>++<mark>",
    # next to whitespace: the split pattern then runs on each side alone, so a
    # space before the token is no longer the leading space of a word
    " <mark>", "<mark> ", " <mark> ", "   <mark>   ", "\n<mark>\n", "a \t<mark>\t b",
    "x  <mark>+  y", "the <mark> reef", "the\n\n<mark>\n\nreef", " <mark>+ <mark> ",
    # inside a word, a number, a contraction, a multi-byte character's neighbours
    "x<mark>y", "the<mark>reef", "re<mark>+ef", "12<mark>345", "1234<mark>+5", "it<mark>'s",
    "it'<mark>s", "caf\u00e9<mark>\u00e9", "\u4e2d<mark>\u6587",
    # nearly one
    "<mark", "mark>", "<Mark>", "<mark >", "< mark>", "<<mark>>", "<mark><mar", "<ma<mark>rk>",
    # beside and inside the spelling of a control token
    "<|eot_id|><mark>", "<mark><|eot_id|>", "<|eot_<mark>id|>", "<|eot_id|<mark>>",
    "<<mark>|eot_id|>", "<|end_of_text<mark>+|>", "<mark>+<|begin_of_text|><mark>",
    "<|eot_id|> <mark> <|end_of_text|>", "<|<mark>|>", "<|eot_id|><|eot_id|",
    "<|begin_of_text|><|end_of_text|><|eot_id|>",
]
SPECIAL_PARTS = ["<mark>", "<mark>+", "<|eot_id|>", "<|end_of_text|>", "<|begin_of_text|>",
                 "<", ">", "|", "<|", "|>", "mark", "+", " ", "\n", "the", "x", "12", "'s",
                 "eot_id", "\u00e9"]

# The same vocabulary with three tokens respelled or retyped, so that special
# tokens overlap: (index, the token it replaces, new spelling, new type). None
# of the three is a part or a result of a merge. Then
#   zq<m      user defined, 4 bytes   its end is the start of <mark>
#   <mark>    user defined, 6 bytes   (unchanged)
#   rk>+<m    user defined, 6 bytes   overlaps <mark> on both sides, same length
#   x<mark>z  control,      8 bytes   contains <mark>; its end is the start of zq<m
VARIANT_EDITS = [(442, "zqx", "zq<m", 4), (444, "<|end_of_text|>", "x<mark>z", 3),
                 (447, "<mark>+", "rk>+<m", 4)]
VARIANT_TEXTS = [
    "zq<mark>",             # the longer token is looked for first: z, q, <mark>
    "<mark>+<mark>",        # equal lengths: the lower id first, so <mark> twice
    "rk>+<mark>", "<mark>+<m", "rk>+<m", "rk>+<mrk>+<m", "zq<m", "zq<mzq<m", "zq<mark>k>+<m",
    "x<mark>z",             # the control token when asked; x, <mark>, z otherwise
    "x<mark>zq<m", "zq<mark>zq<m", "ax<mark>zb", "xx<mark>zz", "x<mark>+<mark>z",
    "<|eot_id|>x<mark>z<|begin_of_text|>", " zq<m ", "the zq<mark> reef", "",
]
VARIANT_PARTS = ["<mark>", "rk>+<m", "zq<m", "x<mark>z", "<|eot_id|>", "<", "m", "a", "rk>",
                 "k", ">", "+", "z", "q", "x", "<m", "zq", " ", "\n", "the"]


def joined_texts(rng, count, parts):
    """Strings made of a few parts each, so that tokens meet, nest and overlap."""
    return ["".join(rng.choice(parts) for _ in range(rng.randint(1, 10))) for _ in range(count)]


def add_special_texts(w, prefix, ref, texts):
    """Both encodings of each text. Returns how many texts differ between them."""
    asked = [ref.encode(t, True) for t in texts]
    plain = [ref.encode(t) for t in texts]
    add_texts(w, prefix, texts, {"ids": asked, "ids_plain": plain})
    return sum(a != b for a, b in zip(asked, plain))


def add_texts(w, prefix, texts, columns):
    """Texts as one byte tensor with offsets, and per column one id tensor."""
    enc = [t.encode("utf-8") for t in texts]
    w.add_bytes(f"{prefix}.text", b"".join(enc))
    w.add_i32(f"{prefix}.text_off", np.cumsum([0] + [len(e) for e in enc]))
    for name, rows in columns.items():
        w.add_i32(f"{prefix}.{name}", [x for r in rows for x in r])
        w.add_i32(f"{prefix}.{name}_off", np.cumsum([0] + [len(r) for r in rows]))


# -------------------------------------------------------- the tiny vocabulary

def train_vocab(size):
    """Plain BPE training on CORPUS: join the most frequent adjacent pair, ties
    by spelling. Returns tokens, types and merges in the layout a GGUF uses."""
    import regex
    from open_clip.tokenizer import bytes_to_unicode
    enc = bytes_to_unicode()
    words = [["".join(enc[b]) for b in p.encode()] for p in regex.findall(PATTERN, CORPUS)]
    tokens, merges = list(enc.values()), []
    extra = [("zqx", 1),                # a token no merge reaches
             ("<|begin_of_text|>", 3), ("<|end_of_text|>", 3), ("<|eot_id|>", 3),
             ("<mark>", 4), ("<mark>+", 4)]     # one a prefix of the other
    while len(tokens) + len(extra) < size:
        count = {}
        for word in words:
            for p in zip(word, word[1:]):
                count[p] = count.get(p, 0) + 1
        a, b = max(count, key=lambda p: (count[p], p))
        merges.append(f"{a} {b}")
        tokens.append(a + b)
        for word in words:
            i = 0
            while i + 1 < len(word):
                if word[i] == a and word[i + 1] == b:
                    word[i:i + 2] = [a + b]
                i += 1
    types = [1] * len(tokens) + [ty for _, ty in extra]
    tokens += [t for t, _ in extra]
    return tokens, types, merges


def add_vocab(w, tokens, types, merges):
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_string("tokenizer.ggml.pre", "llama-bpe")
    w.add_string_array("tokenizer.ggml.tokens", tokens)
    w.add_i32_array("tokenizer.ggml.token_type", types)
    w.add_string_array("tokenizer.ggml.merges", merges)
    w.add_u32("tokenizer.ggml.bos_token_id", tokens.index("<|begin_of_text|>"))
    w.add_u32("tokenizer.ggml.eos_token_id", tokens.index("<|eot_id|>"))


VOCAB = 448


def make_tokenizer():
    rng = random.Random(SEED)
    tokens, types, merges = train_vocab(VOCAB)
    ref = RefTokenizer(tokens, types, merges)
    w = Writer(str(FIXTURES / "tokenizer.gguf"))
    w.add_string("general.architecture", "tc-tokenizer-fixtures")
    w.add_u32("fixtures.seed", SEED)
    add_vocab(w, tokens, types, merges)
    add_version(w)
    add_classes(w, unicode_classes())

    texts = TEXTS + [CORPUS, "zqx zqx", "xzqx"] + random_texts(rng, 1500)
    # The pieces below are those of the whole text, which is only what the
    # encoder sees when no special token cuts the text first.
    assert all(ref.partition(t, True) == [t] for t in texts)
    add_texts(w, "plain", texts, {
        "ids": [ref.encode(t) for t in texts],
        "pieces": [[len(p.encode("utf-8")) for p in ref.split(t)] for t in texts]})

    rng_sp = random.Random(SEED + 3)
    sp = SPECIAL_TEXTS + joined_texts(rng_sp, 240, SPECIAL_PARTS)
    n_sp = add_special_texts(w, "special", ref, sp)

    vt, vty = list(tokens), list(types)
    for at, was, name, ty in VARIANT_EDITS:
        assert vt[at] == was and name not in vt, (at, was, name)
        vt[at], vty[at] = name, ty
    add_texts(w, "variant.edit", [name for _, _, name, _ in VARIANT_EDITS], {})
    w.add_i32("variant.edit_id", [at for at, _, _, _ in VARIANT_EDITS])
    w.add_i32("variant.edit_type", [ty for _, _, _, ty in VARIANT_EDITS])
    var = VARIANT_TEXTS + joined_texts(rng_sp, 300, VARIANT_PARTS)
    n_var = add_special_texts(w, "variant", RefTokenizer(vt, vty, merges), var)

    n = w.write()
    print(f"wrote {w.path}  ({n / 1024:.1f} KiB; {len(tokens)} tokens, {len(merges)} merges, "
          f"{len(texts)} texts; {len(sp)} with special tokens, {n_sp} of them read differently "
          f"on request; {len(var)} on the variant vocabulary, {n_var})")


# --------------------------------------------------------- the real vocabulary

def read_metadata(path, keys):
    """Just enough of a GGUF v3 reader to take named metadata in place."""
    fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q",
           11: "q", 12: "d"}
    out = {}
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        magic, _, _, n_kv = struct.unpack_from("<IIQQ", m, 0)
        assert magic == gw.MAGIC, "not a GGUF file"
        p = 24

        def string():
            nonlocal p
            n, = struct.unpack_from("<Q", m, p)
            s = m[p + 8:p + 8 + n]
            p += 8 + n
            return s.decode("utf-8")

        def value(ty):
            nonlocal p
            if ty == gw.T_STRING:
                return string()
            if ty == gw.T_ARRAY:
                ety, n = struct.unpack_from("<IQ", m, p)
                p += 12
                if ety == gw.T_STRING:
                    return [string() for _ in range(n)]
                v = struct.unpack_from(f"<{n}{fmt[ety]}", m, p)
                p += struct.calcsize(f"<{n}{fmt[ety]}")
                return list(v)
            v, = struct.unpack_from("<" + fmt[ty], m, p)
            p += struct.calcsize("<" + fmt[ty])
            return v

        for _ in range(n_kv):
            key = string()
            ty, = struct.unpack_from("<I", m, p)
            p += 4
            v = value(ty)
            if key in keys:
                out[key] = v
    return out


REAL_SPECIAL_TEXTS = [
    "<|begin_of_text|>", "<|end_of_text|>", "<|eot_id|>", "<|eom_id|>", "<|python_tag|>",
    "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a helpful "
    "assistant<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n",
    "<|python_tag|>brave_search.call(query=\"reef\")<|eom_id|>",
    "<|reserved_special_token_0|><|reserved_special_token_2|><|reserved_special_token_24|>",
    "<|finetune_right_pad_id|> <|eot_id|> \n<|end_of_text|>", "a<|eot_id|", "|eot_id|>",
    "<|eot_id|><|eot_id|", "<|EOT_ID|>", "<| eot_id |>", "<|eot_<|eom_id|>id|>",
    "<|<|eot_id|>|>", "the<|eot_id|>reef", " <|eot_id|> ", "12<|eom_id|>345", "it<|eot_id|>'s", "",
]
REAL_SPECIAL_PARTS = ["<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "<|begin_of_text|>",
                      "<|start_header_id|>", "<|end_header_id|>", "<|python_tag|>",
                      "<|reserved_special_token_7|>", "<|", "|>", "<", ">", "|", "eot_id",
                      "_", " ", "\n", "the", "12", "'s"]


def make_tokenizer_real(path):
    rng = random.Random(SEED + 1)
    k = "tokenizer.ggml."
    md = read_metadata(path, {k + "model", k + "pre", k + "tokens", k + "token_type",
                              k + "merges"})
    assert (md[k + "model"], md[k + "pre"]) == ("gpt2", "llama-bpe")
    tokens, types, merges = md[k + "tokens"], md[k + "token_type"], md[k + "merges"]
    ref = RefTokenizer(tokens, types, merges)
    w = Writer(str(FIXTURES / "tokenizer_real.gguf"))
    w.add_string("general.architecture", "tc-tokenizer-fixtures")
    w.add_u32("fixtures.seed", SEED + 1)
    w.add_u32("real.n_vocab", len(tokens))
    w.add_u32("real.n_merges", len(merges))
    add_version(w)
    texts = TEXTS + [CORPUS] + random_texts(rng, 300)
    ids = [ref.encode(t) for t in texts]
    add_texts(w, "plain", texts, {"ids": ids})
    # Control tokens by the names the Llama 3.1 prompt format publishes. A name
    # that is no token of the file is text in both encodings.
    sp = REAL_SPECIAL_TEXTS + joined_texts(random.Random(SEED + 4), 120, REAL_SPECIAL_PARTS)
    n_sp = add_special_texts(w, "special", ref, sp)
    n_user = sum(ty == 4 for ty in types)
    n = w.write()
    print(f"wrote {w.path}  ({n / 1024:.1f} KiB; {len(texts)} texts, "
          f"{sum(map(len, ids))} ids; {len(sp)} with special tokens, {n_sp} of them read "
          f"differently on request; the vocabulary has {n_user} user-defined tokens)")


# ------------------------------------------------------------- the tiny models

class TinyLM:
    """A Llama-family causal LM, random weights, float64 reference forward."""

    def __init__(self, seed, vocab, d, heads, kv, layers, ffn, base, factor, tied, eps=1e-5):
        import torch
        self.t = torch
        self.vocab, self.d, self.H, self.G = vocab, d, heads, kv
        self.L, self.F, self.base, self.factor, self.eps = layers, ffn, base, factor, eps
        self.hd = d // heads
        rng = np.random.default_rng(seed)

        def mat(n_out, n_in, gain=1.0):
            return (rng.standard_normal((n_out, n_in)) * gain / np.sqrt(n_in)).astype(np.float32)

        def gamma():
            return (1.0 + 0.2 * rng.standard_normal(d)).astype(np.float32)
        w = {"token_embd.weight": rng.standard_normal((vocab, d)).astype(np.float32)}
        if factor is not None:
            w["rope_freqs.weight"] = np.asarray(factor, dtype=np.float32)
        for i in range(layers):
            b = f"blk.{i}."
            # q and k get a gain so that attention is peaked, not near uniform
            w[b + "attn_norm.weight"] = gamma()
            w[b + "attn_q.weight"] = mat(d, d, 1.7)
            w[b + "attn_k.weight"] = mat(kv * self.hd, d, 1.7)
            w[b + "attn_v.weight"] = mat(kv * self.hd, d)
            w[b + "attn_output.weight"] = mat(d, d)
            w[b + "ffn_norm.weight"] = gamma()
            w[b + "ffn_gate.weight"] = mat(ffn, d, 1.5)
            w[b + "ffn_up.weight"] = mat(ffn, d, 1.5)
            w[b + "ffn_down.weight"] = mat(d, ffn)
        w["output_norm.weight"] = gamma()
        if not tied:
            w["output.weight"] = mat(vocab, d, 4.0)
        self.w = w

    def write(self, path, vocab=None, ctx=256):
        w = Writer(str(path))
        w.add_string("general.architecture", "llama")
        w.add_string("general.name", "random weights, a test fixture")
        for k, v in (("block_count", self.L), ("context_length", ctx),
                     ("embedding_length", self.d), ("feed_forward_length", self.F),
                     ("attention.head_count", self.H), ("attention.head_count_kv", self.G),
                     ("rope.dimension_count", self.hd), ("vocab_size", self.vocab)):
            w.add_u32("llama." + k, v)
        w.add_f32("llama.rope.freq_base", self.base)
        w.add_f32("llama.attention.layer_norm_rms_epsilon", self.eps)
        if vocab is not None:
            add_vocab(w, *vocab)
        for name, arr in self.w.items():
            w.add_tensor(name, arr)
        print(f"wrote {path}  ({w.write() / 1024:.1f} KiB)")

    def rope(self, x, pos):
        """x [heads, T, hd]. Adjacent pairs as complex numbers, times e^(i angle)."""
        t = self.t
        f = t.tensor(np.float64(np.float32(self.base)), dtype=x.dtype) ** (
            -t.arange(0, self.hd, 2, dtype=x.dtype) / self.hd)
        if self.factor is not None:
            f = f / t.tensor(np.asarray(self.factor, dtype=np.float32)).to(x.dtype)
        ang = t.outer(pos.to(x.dtype), f)
        z = t.view_as_complex(x.reshape(*x.shape[:-1], -1, 2).contiguous())
        y = t.view_as_real(z * t.polar(t.ones_like(ang), ang)).reshape(x.shape)
        from timm.layers.pos_embed_sincos import apply_rot_embed
        z2 = apply_rot_embed(x, ang.sin().repeat_interleave(2, -1),
                             ang.cos().repeat_interleave(2, -1))
        assert (y - z2).abs().max() < (1e-12 if x.dtype == t.float64 else 1e-5)
        return y

    def forward(self, ids, dtype):
        """[T] ids to the taps and the logits, whole sequence at once."""
        t, fn = self.t, self.t.nn.functional
        w = {k: t.tensor(v).to(dtype) for k, v in self.w.items()}
        eps = float(np.float32(self.eps))
        T, pos = len(ids), t.arange(len(ids))
        heads = lambda y, n: y.view(T, n, self.hd).transpose(0, 1)
        norm = lambda y, g: fn.rms_norm(y, (self.d,), g, eps)
        x = w["token_embd.weight"][t.tensor(ids)]
        taps = {"embd": x}
        for i in range(self.L):
            b = f"blk.{i}."
            h = norm(x, w[b + "attn_norm.weight"])
            q = self.rope(heads(h @ w[b + "attn_q.weight"].T, self.H), pos)
            k = self.rope(heads(h @ w[b + "attn_k.weight"].T, self.G), pos)
            v = heads(h @ w[b + "attn_v.weight"].T, self.G)
            k, v = (y.repeat_interleave(self.H // self.G, 0) for y in (k, v))
            a = fn.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + a.transpose(0, 1).reshape(T, self.d) @ w[b + "attn_output.weight"].T
            h = norm(x, w[b + "ffn_norm.weight"])
            g = fn.silu(h @ w[b + "ffn_gate.weight"].T) * (h @ w[b + "ffn_up.weight"].T)
            x = x + g @ w[b + "ffn_down.weight"].T
            if i == 0:
                taps["blk0"] = x
        taps["blk_last"] = x
        x = norm(x, w["output_norm.weight"])
        taps["norm"] = x
        taps["logits"] = x @ w.get("output.weight", w["token_embd.weight"]).T
        return taps


def make_lm():
    import torch
    t = torch
    out = Writer(str(FIXTURES / "lm_ref.gguf"))
    out.add_string("general.architecture", "tc-lm-fixtures")
    out.add_u32("fixtures.seed", SEED)
    rng = np.random.default_rng(SEED)

    # Grouped-query heads (4 on 2), a rope_freqs table, its own output matrix,
    # and the tokenizer; then the other branch of each: one kv head per head, no
    # table, output tied to the embedding.
    hd = 16
    factor = [1.0, 1.0, 1.0, 1.25, 2.5, 5.0, 8.0, 8.0]
    models = {
        "lm": (TinyLM(SEED, VOCAB, 64, 4, 2, 2, 96, 500000.0, factor, False),
               FIXTURES / "lm.gguf", train_vocab(VOCAB)),
        "lm_tied": (TinyLM(SEED + 1, 40, 24, 3, 3, 1, 32, 10000.0, None, True),
                    FIXTURES / "lm_tied.gguf", None)}
    for name, (m, path, vocab) in models.items():
        m.write(path, vocab)
        ids = rng.integers(0, m.vocab, 49).tolist()
        ref = m.forward(ids, t.float64)
        f32 = m.forward(ids, t.float32)
        out.add_i32(f"{name}.tokens", ids)
        for k, v in ref.items():
            out.add_tensor(f"{name}.{k}", v.numpy())
            print(f"  {name}.{k:9s} |x| max {v.abs().max():.3f}   torch fp32 differs by "
                  f"{(f32[k].double() - v).abs().max():.2e}")

    # ---- the ops alone. Positions start past zero, and rows differ in scale.
    f64 = lambda a: t.tensor(np.asarray(a, dtype=np.float32)).double()
    x = rng.standard_normal((5, 48)) * np.array([1, 1e-4, 1e3, 30, 1])[:, None]
    g = rng.standard_normal(48)
    out.add_tensor("rmsnorm.x", x)
    out.add_tensor("rmsnorm.gamma", g)
    out.add_tensor("rmsnorm.out", t.nn.functional.rms_norm(
        f64(x), (48,), f64(g), float(np.float32(1e-5))).numpy())
    a = np.concatenate([np.linspace(-100, 100, 201), rng.standard_normal(56) * 3])
    b = rng.standard_normal(257)
    out.add_tensor("swiglu.gate", a)
    out.add_tensor("swiglu.up", b)
    out.add_tensor("swiglu.out", (t.nn.functional.silu(f64(a)) * f64(b)).numpy())
    m = models["lm"][0]
    x = rng.standard_normal((7, 3 * hd))
    for pos0 in (0, 5, 100000):
        y = m.rope(f64(x).view(7, 3, hd).transpose(0, 1), t.arange(pos0, pos0 + 7))
        out.add_tensor(f"rope.out{pos0}", y.transpose(0, 1).reshape(7, 3 * hd).numpy())
    out.add_tensor("rope.x", x)
    out.add_tensor("rope.factor", np.asarray(factor))
    T, pos0, H, G, w = 6, 9, 6, 2, 8
    q = rng.standard_normal((T, H * w)) * 1.5
    k, v = (rng.standard_normal((pos0 + T, G * w)) * 1.5 for _ in range(2))
    split = lambda y, n: f64(y).view(-1, n, w).transpose(0, 1)
    K, V = (split(y, G).repeat_interleave(H // G, 0) for y in (k, v))
    mask = t.ones(T, pos0 + T, dtype=t.bool).tril(pos0)
    y = t.nn.functional.scaled_dot_product_attention(split(q, H), K, V, attn_mask=mask)
    for n, arr in (("q", q), ("k", k), ("v", v),
                   ("out", y.transpose(0, 1).reshape(T, H * w).numpy())):
        out.add_tensor(f"gqa.{n}", arr)
    print(f"wrote {out.path}  ({out.write() / 1024:.1f} KiB)")


# ----------------------------------------------------------------------- json

def json_ok(data):
    """Is this exactly one JSON object, by Python's parser? Python accepts NaN and
    Infinity, which RFC 8259 does not, and ignores whitespace after the end, which
    the engine's acceptor does not."""
    import json

    def constant(name):
        raise ValueError(name)
    try:
        text = data.decode("utf-8")
        return (isinstance(json.loads(text, parse_constant=constant), dict)
                and not text.endswith((" ", "\t", "\n", "\r")))
    except (ValueError, RecursionError):
        return False


def make_json():
    import json
    rng = random.Random(SEED + 2)
    strings = ["", "a", "caf\u00e9", "\u4e2d\U0001f600", 'q"\\/', "\n\t\b\f\r", "\u0000\u001f",
               "\ud7ff\ue000\uffff\U00010000\U0010ffff", "\u0080\u07ff\u0800", "true"]
    atoms = [0, -0.0, 7, -12, 1.5, -0.25, 1e30, 1e-7, 120, True, False, None]

    def value(depth):
        r = rng.random()
        if depth > 4 or r < 0.35:
            return rng.choice(atoms)
        if r < 0.6:
            return rng.choice(strings)
        if r < 0.8:
            return [value(depth + 1) for _ in range(rng.randint(0, 3))]
        return {rng.choice(strings): value(depth + 1) for _ in range(rng.randint(0, 3))}

    pieces = [b'"', b"\\", b"{", b"}", b"[", b"]", b",", b":", b" ", b"\n", b"0", b"1", b"-", b"+",
              b".", b"e", b"E", b"t", b"\\u", b"\\u00e9", b"\\ud800", b"\\x", b"\x00", b"\x1f",
              b"\x7f", b"\x80", b"\xc0\xaf", b"\xc3", b"\xed\xa0\x80", b"\xf4\x90\x80\x80",
              b"\xe0\x80\x80", b"null", b"NaN", b"Infinity", b"\x0b", b"\xc2\xa0", b"01", b"1.", b"1e5",
              b"1E+05", b"-0", b".5", b"''", b"//"]
    cases = [b"", b"{", b"{}", b" {}", b"{} ", b"[]", b"0", b'"a"', b"{}{}", b"{},", b"\xef\xbb\xbf{}",
             b'{"a":01}', b'{"a":-}', b'{"a":1.e5}', b'{"a":0e0}', b'{"a":-0.0E-00}', b'{"a":1,}',
             b'{"a":[1,]}', b'{,}', b'{"a"}', b'{"a":}', b"{'a':1}", b'{"a":tru}', b'{"a":nulll}',
             b'{"a":[}', b'{"a":{]}', b'{"a":1 2}', b'{"a":"\t"}', b'{"\\u12g4":1}', b'{"a":1,"a":2}']
    for _ in range(4000):
        d = {rng.choice(strings): value(1) for _ in range(rng.randint(0, 3))}
        sep = rng.choice([(",", ":"), (", ", ": "), (" ,\n", "\t: ")])
        b = json.dumps(d, ensure_ascii=rng.random() < 0.5, separators=sep).encode("utf-8")
        for _ in range(rng.choice([0, 1, 1, 1, 2])):
            at, cut = rng.randint(0, len(b)), rng.randint(0, 2)
            b = b[:at] + (rng.choice(pieces) if rng.random() < 0.7 else b"") + b[at + cut:]
        cases.append(b)
    verdict = [int(json_ok(c)) for c in cases]
    w = Writer(str(FIXTURES / "json.gguf"))
    w.add_string("general.architecture", "tc-json-fixtures")
    w.add_u32("fixtures.seed", SEED + 2)
    w.add_bytes("json.text", b"".join(cases))
    w.add_i32("json.text_off", np.cumsum([0] + [len(c) for c in cases]))
    w.add_i32("json.valid", verdict)
    print(f"wrote {w.path}  ({w.write() / 1024:.1f} KiB; {len(cases)} cases, "
          f"{sum(verdict)} valid)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("tokenizer")
    sub.add_parser("tokenizer-real").add_argument("model")
    sub.add_parser("lm")
    sub.add_parser("json")
    ap.add_argument("--age-from-list", action="store_true",
                    help=f"tokenizer fixtures on a Python whose character database is not Unicode "
                         f"{UNICODE_VERSION}: take what that version had assigned from the list of "
                         f"tools/gen_unicode_tables.py. The fixture then is no check of that list.")
    args = ap.parse_args()
    global AGE_FROM_LIST
    AGE_FROM_LIST = args.age_from_list
    if args.what == "tokenizer":
        make_tokenizer()
    elif args.what == "lm":
        make_lm()
    elif args.what == "json":
        make_json()
    else:
        make_tokenizer_real(args.model)


if __name__ == "__main__":
    main()
