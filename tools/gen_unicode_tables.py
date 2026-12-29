#!/usr/bin/env python3
"""Generate src/unicode_tables.h: the classes of the split pattern, as of one
named Unicode version.

The llama-bpe pre-tokenizer pattern uses \\p{L}, \\p{N} and \\s. POSIX regex has
no Unicode property classes, so the pre-tokenizer in src/tokenizer.c is
hand-written and needs its own classification tables.

Which code points are letters and numbers depends on the Unicode version, and
every engine that runs this pattern carries another one. So the version is a
definition, written down once below (UNICODE_VERSION, with the reason), and
the table is that version exactly. It does not follow a package.

How the table is made. The three constructs are asked of the `regex` package,
one code point at a time, and not of Python's unicodedata: \\s is not
str.isspace() (U+001C..U+001F are whitespace to the second and not to the
first). The package carries a newer Unicode than the definition and has no Age
property to ask for an older one, so the code points assigned in between are
listed here (LATER, from the public DerivedAge.txt) and taken out. MEASURED
2026-12-25: what is left equals the Unicode 15.0.0 data files on every code
point, for letters, numbers and whitespace (--verify-ucd repeats that).

    .venv/bin/python tools/gen_unicode_tables.py --check    # header == definition?
    .venv/bin/python tools/gen_unicode_tables.py --write    # regenerate it
    .venv/bin/python tools/gen_unicode_tables.py --print    # to stdout
    .venv/bin/python tools/gen_unicode_tables.py --print --as-of 17.0.0
                              # another version's table, to compare with; never written
    .venv/bin/python tools/gen_unicode_tables.py --verify-ucd [--ucd-dir DIR]
                              # LATER and the classes against the public data files

--verify-ucd is the only mode that reads the network, and only when asked: it
fetches three files from unicode.org (or reads them from DIR/<version>/<name>),
refuses any whose SHA-256 is not the one written below, and compares. Nothing
else here, and nothing in `make`, needs those files.

The package version is pinned here as well as in requirements.txt, and a
different installed version is refused. Moving to a new one does not move the
classes: change the pin in requirements.txt and REGEX_VERSION below; if the new
version carries a newer Unicode, set REGEX_UNICODE, add the code points assigned
since to LATER and the hash of the DerivedAge.txt they came from; then run
--verify-ucd and --check --new-regex-version. The classes must come out the
same; the header changes only where it names the package. `make test` checks
the table against classes the fixture generator worked out another way
(tools/gen_lm_fixtures.py, tests/test_tokenizer.c).

Changing UNICODE_VERSION is changing the tokenizer: the table, the tokenizer
fixtures, the constant of the same name in tools/gen_lm_fixtures.py and the
version test_tokenizer names all move in one commit, with the reason.
"""
import argparse
import hashlib
import importlib.metadata
import os
import re
import sys
from pathlib import Path

REGEX_VERSION = "2026.9.3"      # the same pin as requirements.txt
REGEX_UNICODE = "17.0.0"        # what that version carries; LATER reaches exactly this far

# The Unicode version of the classes. A definition of the tokenizer, not a
# property of an installed package: it does not move when a package does.
#
# Why 15.0.0. A model knows the pieces its training text was cut into. The
# reference tokenizer of the Llama 3 family is tiktoken (meta-llama/llama3,
# llama/tokenizer.py; its requirements.txt pins tiktoken==0.4.0). tiktoken
# compiles the pattern with fancy-regex, which hands \p{L}, \p{N} and \s to the
# Rust regex crate, whose tables are generated into regex-syntax. Those tables
# were Unicode 15.0.0 from regex-syntax 0.6.28 (2022-11-05) to 0.8.4, and
# 16.0.0 from 0.8.5 (2024-09-29); they were never 15.1. tiktoken commits no
# Cargo.lock, so a wheel carries the regex-syntax current on the day it was
# built, and every release from the first (0.1.1, 2022-12-15) to 0.7.0
# (2024-05-13) falls inside the 15.0.0 window. That tokenizer file was last
# changed on 2024-04-15. The reference code of Llama 3.1 (meta-llama/
# llama-models, first commit 2024-07-23) uses tiktoken with the same pattern
# and names no version; 0.7.0 was the newest that day. So a code point that
# Unicode 15.0.0 had not assigned was of no class when the text these models
# learned from was tokenized: not a letter, not a number.
#
# MEASURED 2026-12-26 for the pinned release, by running it
# (tools/measure_tiktoken_classes.py, in a throwaway environment and outside
# `make`): tiktoken 0.4.0, asked for the class of each of the 1,112,064 scalar
# values with the three probes of test_tokenizer, gives the table of this file
# on every one: 136,104 letters, 1,831 numbers, 25 whitespace, 0 differences.
# The same reading differs from the Unicode data files of 14.0.0 on 4,388 code
# points, of 15.1.0 on 622 and of 16.0.0 on 5,004, and from those of 15.0.0 on
# none. The binary: tiktoken-0.4.0-cp310-cp310-macosx_11_0_arm64.whl from PyPI
# (SHA-256 450d5048...963c1285, whole in the script), built 2023-05-07, on
# CPython 3.10.0; it names fancy-regex 0.10.0, regex 1.8.1 and regex-syntax
# 0.7.1 inside, a regex-syntax of the 15.0.0 window above. The four Linux
# x86_64 wheels of 0.4.0 name the same three crates (read, not run).
# Still DERIVED from the sources and dates above (read 2026-12-25): the other
# releases up to 0.7.0, and that the training text was cut by such a build;
# which build that was is not published.
#
# What else is in use, by the same reading. Hugging Face tokenizers ran the
# pattern on Oniguruma up to 0.23: Unicode 14.0.0 up to 0.21.0 (2024-11; the
# lock file of its Python binding names onig 6.4.0, and the Oniguruma in that
# says 14.0.0), 16.0.0 by 0.21.4. llama.cpp's table is 15.1.0 (MEASURED: its
# src/unicode-data.cpp equals the 15.1.0 data files on letters and numbers at
# every commit of that file from 2024-05-09 to 2026-12-21), while its generator
# reads whatever is latest.
# The `regex` package went 15.0.0, 15.1.0, 16.0.0, 17.0.0 and, one release
# after the pin here, 18.0.0; tiktoken itself builds on 16.0.0 since 0.8.0. No
# two of them agree for long. That is the reason to name a version and not to
# follow one of them.
UNICODE_VERSION = "15.0.0"

# Every code point first assigned after UNICODE_VERSION, up to REGEX_UNICODE,
# with the version that assigned it: the Age property of DerivedAge-17.0.0.txt.
# 10,615 code points in 97 ranges; --verify-ucd holds the list to that file.
LATER = (
    (0x0088F, 0x0088F, "17.0"), (0x00897, 0x00897, "16.0"), (0x00C5C, 0x00C5C, "17.0"),
    (0x00CDC, 0x00CDC, "17.0"), (0x01ACF, 0x01ADD, "17.0"), (0x01AE0, 0x01AEB, "17.0"),
    (0x01B4E, 0x01B4F, "16.0"), (0x01B7F, 0x01B7F, "16.0"), (0x01C89, 0x01C8A, "16.0"),
    (0x020C1, 0x020C1, "17.0"), (0x02427, 0x02429, "16.0"), (0x02B96, 0x02B96, "17.0"),
    (0x02FFC, 0x02FFF, "15.1"), (0x031E4, 0x031E5, "16.0"), (0x031EF, 0x031EF, "15.1"),
    (0x0A7CB, 0x0A7CD, "16.0"), (0x0A7CE, 0x0A7CF, "17.0"), (0x0A7D2, 0x0A7D2, "17.0"),
    (0x0A7D4, 0x0A7D4, "17.0"), (0x0A7DA, 0x0A7DC, "16.0"), (0x0A7F1, 0x0A7F1, "17.0"),
    (0x0FBC3, 0x0FBD2, "17.0"), (0x0FD90, 0x0FD91, "17.0"), (0x0FDC8, 0x0FDCE, "17.0"),
    (0x105C0, 0x105F3, "16.0"), (0x10940, 0x10959, "17.0"), (0x10D40, 0x10D65, "16.0"),
    (0x10D69, 0x10D85, "16.0"), (0x10D8E, 0x10D8F, "16.0"), (0x10EC2, 0x10EC4, "16.0"),
    (0x10EC5, 0x10EC7, "17.0"), (0x10ED0, 0x10ED8, "17.0"), (0x10EFA, 0x10EFB, "17.0"),
    (0x10EFC, 0x10EFC, "16.0"), (0x11380, 0x11389, "16.0"), (0x1138B, 0x1138B, "16.0"),
    (0x1138E, 0x1138E, "16.0"), (0x11390, 0x113B5, "16.0"), (0x113B7, 0x113C0, "16.0"),
    (0x113C2, 0x113C2, "16.0"), (0x113C5, 0x113C5, "16.0"), (0x113C7, 0x113CA, "16.0"),
    (0x113CC, 0x113D5, "16.0"), (0x113D7, 0x113D8, "16.0"), (0x113E1, 0x113E2, "16.0"),
    (0x116D0, 0x116E3, "16.0"), (0x11B60, 0x11B67, "17.0"), (0x11BC0, 0x11BE1, "16.0"),
    (0x11BF0, 0x11BF9, "16.0"), (0x11DB0, 0x11DDB, "17.0"), (0x11DE0, 0x11DE9, "17.0"),
    (0x11F5A, 0x11F5A, "16.0"), (0x13460, 0x143FA, "16.0"), (0x16100, 0x16139, "16.0"),
    (0x16D40, 0x16D79, "16.0"), (0x16EA0, 0x16EB8, "17.0"), (0x16EBB, 0x16ED3, "17.0"),
    (0x16FF2, 0x16FF6, "17.0"), (0x187F8, 0x187FF, "17.0"), (0x18CFF, 0x18CFF, "16.0"),
    (0x18D09, 0x18D1E, "17.0"), (0x18D80, 0x18DF2, "17.0"), (0x1CC00, 0x1CCF9, "16.0"),
    (0x1CCFA, 0x1CCFC, "17.0"), (0x1CD00, 0x1CEB3, "16.0"), (0x1CEBA, 0x1CED0, "17.0"),
    (0x1CEE0, 0x1CEF0, "17.0"), (0x1E5D0, 0x1E5FA, "16.0"), (0x1E5FF, 0x1E5FF, "16.0"),
    (0x1E6C0, 0x1E6DE, "17.0"), (0x1E6E0, 0x1E6F5, "17.0"), (0x1E6FE, 0x1E6FF, "17.0"),
    (0x1F6D8, 0x1F6D8, "17.0"), (0x1F777, 0x1F77A, "17.0"), (0x1F8B2, 0x1F8BB, "16.0"),
    (0x1F8C0, 0x1F8C1, "16.0"), (0x1F8D0, 0x1F8D8, "17.0"), (0x1FA54, 0x1FA57, "17.0"),
    (0x1FA89, 0x1FA89, "16.0"), (0x1FA8A, 0x1FA8A, "17.0"), (0x1FA8E, 0x1FA8E, "17.0"),
    (0x1FA8F, 0x1FA8F, "16.0"), (0x1FABE, 0x1FABE, "16.0"), (0x1FAC6, 0x1FAC6, "16.0"),
    (0x1FAC8, 0x1FAC8, "17.0"), (0x1FACD, 0x1FACD, "17.0"), (0x1FADC, 0x1FADC, "16.0"),
    (0x1FADF, 0x1FADF, "16.0"), (0x1FAE9, 0x1FAE9, "16.0"), (0x1FAEA, 0x1FAEA, "17.0"),
    (0x1FAEF, 0x1FAEF, "17.0"), (0x1FBCB, 0x1FBEF, "16.0"), (0x1FBFA, 0x1FBFA, "17.0"),
    (0x2B73A, 0x2B73F, "17.0"), (0x2CEA2, 0x2CEAD, "17.0"), (0x2EBF0, 0x2EE5D, "15.1"),
    (0x323B0, 0x33479, "17.0"),
)
# The versions LATER can tell apart: the definition, then each step up to the
# package's own. --print --as-of takes any of them.
VERSIONS = ("15.0.0", "15.1.0", "16.0.0", "17.0.0")

# The public files --verify-ucd reads, each with the SHA-256 it must have
# (taken on 2026-12-25 from https://www.unicode.org/Public/<version>/ucd/<path>).
UCD_URL = "https://www.unicode.org/Public/{version}/ucd/{path}"
UCD_FILES = {
    "age": (REGEX_UNICODE, "DerivedAge.txt",
            "f8ecdf768bdc210f201abd271d9bc587825618a86a7046a8146cc816393f1998"),
    "category": (UNICODE_VERSION, "extracted/DerivedGeneralCategory.txt",
                 "fe29a45c0882500e591140aaa5c4f5067e6a5d746806148af34400c48b9c06f9"),
    "props": (UNICODE_VERSION, "PropList.txt",
              "e05c0a2811d113dae4abd832884199a3ea8d187ee1b872d8240a788a96540bfd"),
}

HEADER = Path(__file__).resolve().parent.parent / "src" / "unicode_tables.h"
MAX_CP = 0x110000
# name in the header, the construct as the pattern writes it
CLASSES = (("uc_letter", r"\p{L}"), ("uc_number", r"\p{N}"), ("uc_space", r"\s"))


def key(version):
    """"15.1" and "15.1.0" as (15, 1): the part of a version Age speaks of."""
    return tuple(int(x) for x in version.split(".")[:2])


def later(version):
    """The code points assigned after that version, as far as LATER knows."""
    return {cp for lo, hi, age in LATER if key(age) > key(version) for cp in range(lo, hi + 1)}


def members(pattern):
    """Every code point the construct matches. Surrogates are asked too: they
    are in none of the classes, and the tokenizer refuses them before this."""
    import regex
    r = regex.compile(pattern)
    return {cp for cp in range(MAX_CP) if r.fullmatch(chr(cp))}


def to_ranges(cps):
    """Collapse code points into (lo, hi) inclusive ranges."""
    out = []
    for cp in sorted(cps):
        if out and out[-1][1] == cp - 1:
            out[-1][1] = cp
        else:
            out.append([cp, cp])
    return out


def unicode_version():
    """The Unicode version the package says it carries. It has no attribute
    for it; its description states it in one sentence."""
    text = importlib.metadata.metadata("regex").get_payload() or ""
    text += importlib.metadata.metadata("regex").get("Description", "") or ""
    m = re.search(r"supports Unicode (\d+\.\d+\.\d+)", text)
    if m is None:
        sys.exit("ABORT: the regex package's description no longer states its "
                 "Unicode version; find it and record it by hand.")
    return m.group(1)


def package_classes(allow_new):
    """The three classes as the installed package has them, whole: its own
    Unicode version. Returns (package version, classes)."""
    import regex
    if regex.__version__ != REGEX_VERSION and not allow_new:
        sys.exit(f"ABORT: regex {regex.__version__} is installed; this table is "
                 f"made with regex {REGEX_VERSION}.\n"
                 f"  The table is Unicode {UNICODE_VERSION} whatever the package, but "
                 f"only a package whose own\n  Unicode version LATER accounts for can "
                 f"produce it.\n"
                 f"  To move the pin on purpose, see the top of this file "
                 f"(--new-regex-version).")
    if unicode_version() != REGEX_UNICODE:
        sys.exit(f"ABORT: regex {regex.__version__} carries Unicode {unicode_version()}, "
                 f"and LATER lists the code points\n  assigned after {UNICODE_VERSION} "
                 f"only up to {REGEX_UNICODE}. Whatever was assigned since would enter "
                 f"the table.\n  Add those code points to LATER (see the top of this "
                 f"file); no flag skips this.")
    got = {name: members(pattern) for name, pattern in CLASSES}

    # What the hand-written matcher in src/tokenizer.c takes for granted.
    L, N, S = got["uc_letter"], got["uc_number"], got["uc_space"]
    everything = set(range(MAX_CP))
    assumed = {
        "the three classes are disjoint": not (L & N or L & S or N & S),
        r"\r, \n and the space are \s": {0x0A, 0x0D, 0x20} <= S,
        r"[^\r\n\p{L}\p{N}] is the complement":
            members(r"[^\r\n\p{L}\p{N}]") == everything - L - N - {0x0A, 0x0D},
        r"[^\s\p{L}\p{N}] is the complement":
            members(r"[^\s\p{L}\p{N}]") == everything - L - N - S,
        r"\S is the complement of \s": members(r"\S") == everything - S,
        # Taking a code point out of a class must leave it in none: true only
        # if nothing assigned later is whitespace.
        "no code point of LATER is whitespace": not (S & later(UNICODE_VERSION)),
    }
    for what, holds in assumed.items():
        if not holds:
            sys.exit(f"ABORT: not true for regex {regex.__version__}: {what}. "
                     f"src/tokenizer.c relies on it.")
    return regex.__version__, got


def as_of(whole, version):
    """The classes of one Unicode version: the package's, less every code point
    that version had not assigned."""
    if version not in VERSIONS:
        sys.exit(f"ABORT: Unicode {version} cannot be made from this package and LATER; "
                 f"the versions are {', '.join(VERSIONS)}.")
    gone = later(version)
    return {name: cps - gone for name, cps in whole.items()}


def render(package, whole, version=UNICODE_VERSION):
    got = as_of(whole, version)
    out = []
    put = out.append
    n = lambda k: f"{k:,}"
    put("/* GENERATED by tools/gen_unicode_tables.py — do not edit by hand.")
    put(" *")
    if version != UNICODE_VERSION:
        put(f" * NOT THE TOKENIZER'S TABLE. This is Unicode {version}, printed to compare with.")
        put(f" * The definition is Unicode {UNICODE_VERSION}; test_tokenizer fails on this file.")
        put(" *")
    put(" * The classes of the llama-bpe split pattern, \\p{L}, \\p{N} and \\s, as of")
    put(f" * Unicode {version}. The version is a definition and follows no package: {UNICODE_VERSION}")
    put(" * is the Unicode version of the tokenizer the Llama 3 and 3.1 models were")
    put(" * trained with (tiktoken, on the Rust regex crate of its day; MEASURED on")
    put(" * tiktoken 0.4.0, the release the reference code of Llama 3 pins, which")
    put(" * gives this table on every code point: tools/measure_tiktoken_classes.py;")
    put(" * the sources are at UNICODE_VERSION in the generator). A code point")
    put(" * assigned later is of no class here, as it was of none then.")
    put(" *")
    put(" * How it is made: for every code point the three constructs were asked of")
    put(f" * regex {package}, which carries Unicode {REGEX_UNICODE}, and the code points first")
    put(f" * assigned after {version} were taken out. For {UNICODE_VERSION} the result equals the")
    put(" * general categories L and N and the property White_Space of the public")
    put(f" * Unicode {UNICODE_VERSION} data files on every code point (--verify-ucd).")
    put(" *")
    put(" * An engine with newer tables classes more code points as letters and numbers,")
    put(f" * and splits a text that holds one of them differently. Against {UNICODE_VERSION}:")
    base = as_of(whole, UNICODE_VERSION)
    for v in VERSIONS[1:]:
        more = as_of(whole, v)
        put(f" *   Unicode {v}   {n(len(more['uc_letter'] - base['uc_letter'])):>6} letters, "
            f"{n(len(more['uc_number'] - base['uc_number'])):>3} numbers more")
    put(" * Whitespace is the same 25 code points in all of them.")
    put(" *")
    put(" * Check:      tools/gen_unicode_tables.py --check   (needs that package)")
    put(" *             make test                             (needs nothing: test_tokenizer")
    put(" *             compares every code point with tests/fixtures/tokenizer.gguf)")
    put(" * Regenerate: tools/gen_unicode_tables.py --write")
    put(" */")
    put("#ifndef TC_UNICODE_TABLES_H")
    put("#define TC_UNICODE_TABLES_H")
    put("")
    put(f'#define UC_TABLES_UNICODE "{version}"')
    put(f'#define UC_TABLES_SOURCE "Unicode {version}: regex {package} (Unicode {REGEX_UNICODE}) '
        f'less the code points assigned later"')
    put("")
    put("typedef struct { unsigned int lo, hi; } uc_range_t;")
    put("")
    for name, pattern in CLASSES:
        rs = to_ranges(got[name])
        put(f"/* {pattern}: {len(got[name])} code points in {len(rs)} ranges */")
        put(f"static const uc_range_t {name}[] = {{")
        for i in range(0, len(rs), 4):
            put("   " + "".join(f" {{0x{lo:05X},0x{hi:05X}}}," for lo, hi in rs[i:i + 4]))
        put("};")
        put(f"#define {name.upper()}_N ((int)(sizeof {name} / sizeof {name}[0]))")
        put("")
    put("#endif /* TC_UNICODE_TABLES_H */")
    return "\n".join(out) + "\n"


def parse(text):
    """The classes a header holds, read back from its ranges."""
    out = {}
    for name, _ in CLASSES:
        body = text.split(f"static const uc_range_t {name}[] = {{")[1].split("};")[0]
        cps = set()
        for lo, hi in re.findall(r"\{0x([0-9A-F]+),0x([0-9A-F]+)\}", body):
            cps.update(range(int(lo, 16), int(hi, 16) + 1))
        out[name] = cps
    return out


def check(package, whole):
    """Every class of the header against the definition, for every code point,
    then the text. Returns the number of problems."""
    got = as_of(whole, UNICODE_VERSION)
    text = HEADER.read_text()
    have = parse(text)
    bad = 0
    for name, pattern in CLASSES:
        only_h, only_d = sorted(have[name] - got[name]), sorted(got[name] - have[name])
        bad += len(only_h) + len(only_d)
        line = (f"  {name:10s} {pattern:6s} header {len(have[name]):6d}  "
                f"Unicode {UNICODE_VERSION} {len(got[name]):6d}  header only {len(only_h)}  "
                f"definition only {len(only_d)}")
        for label, cps in (("header only", only_h), ("definition only", only_d)):
            if cps:
                line += f"\n      {label}: " + " ".join(f"U+{c:04X}" for c in cps[:8]) \
                        + (" ..." if len(cps) > 8 else "")
        print(line)
    if bad == 0 and text != render(package, whole):
        print("  the classes agree, but the file is not what --write produces "
              "(edited by hand, or made by another version of this script)")
        bad = 1
    print(f"{HEADER.name}: " + ("matches" if bad == 0 else "DOES NOT match")
          + f" Unicode {UNICODE_VERSION} (regex {package} less the code points assigned later)"
          + f" on all {MAX_CP} code points")
    return bad


def ucd_file(which, ucd_dir):
    """One of the public data files, from DIR or from unicode.org, as text.
    Refused unless its SHA-256 is the one written in UCD_FILES."""
    version, path, want = UCD_FILES[which]
    if ucd_dir:
        src = Path(ucd_dir) / version / Path(path).name
        data = src.read_bytes()
    else:
        import urllib.request
        src = UCD_URL.format(version=version, path=path)
        with urllib.request.urlopen(src, timeout=60) as r:
            data = r.read()
    have = hashlib.sha256(data).hexdigest()
    if have != want:
        sys.exit(f"ABORT: {src}\n  has SHA-256 {have}\n  and not        {want}\n"
                 f"  Not the file this list was taken from; nothing was compared.")
    print(f"  {src}: SHA-256 ok")
    return data.decode("utf-8")


def ucd_rows(text):
    """(first, last, fields) of every data line of a UCD file."""
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line:
            f = [x.strip() for x in line.split(";")]
            lo, _, hi = f[0].partition("..")
            yield int(lo, 16), int(hi or lo, 16), f[1:]


def verify_ucd(package, whole, ucd_dir):
    """LATER against DerivedAge of the package's Unicode version, and the
    classes of the definition against the data files of that version. Returns
    the number of differences found."""
    age = {}
    for lo, hi, f in ucd_rows(ucd_file("age", ucd_dir)):
        for cp in range(lo, hi + 1):
            age[cp] = f[0]
    listed = {cp: a for lo, hi, a in LATER for cp in range(lo, hi + 1)}
    in_file = {cp: a for cp, a in age.items() if key(a) > key(UNICODE_VERSION)}
    bad_age = sorted(cp for cp in set(listed) | set(in_file) if listed.get(cp) != in_file.get(cp))
    print(f"  LATER: {len(listed)} code points; DerivedAge-{REGEX_UNICODE} has {len(in_file)} "
          f"assigned after {UNICODE_VERSION}; {len(bad_age)} differ"
          + "".join(f" U+{c:04X}" for c in bad_age[:8]))

    want = {name: set() for name, _ in CLASSES}
    for lo, hi, f in ucd_rows(ucd_file("category", ucd_dir)):
        name = {"L": "uc_letter", "N": "uc_number"}.get(f[0][0])
        if name:
            want[name].update(range(lo, hi + 1))
    for lo, hi, f in ucd_rows(ucd_file("props", ucd_dir)):
        if f[0] == "White_Space":
            want["uc_space"].update(range(lo, hi + 1))
    got = as_of(whole, UNICODE_VERSION)
    bad = len(bad_age)
    for name, pattern in CLASSES:
        diff = sorted(got[name] ^ want[name])
        bad += len(diff)
        print(f"  {name:10s} {pattern:6s} regex {package} less LATER {len(got[name]):6d}  "
              f"Unicode {UNICODE_VERSION} files {len(want[name]):6d}  differ {len(diff)}"
              + "".join(f" U+{c:04X}" for c in diff[:8]))
    print(("the definition EQUALS" if bad == 0 else "the definition DOES NOT equal")
          + f" the Unicode {UNICODE_VERSION} data files on all {MAX_CP} code points")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true",
                      help="compare src/unicode_tables.h with the definition; exit 1 if they differ")
    mode.add_argument("--write", action="store_true", help="write src/unicode_tables.h")
    mode.add_argument("--print", action="store_true", help="print the header to stdout")
    mode.add_argument("--verify-ucd", action="store_true",
                      help="compare LATER and the classes with the public Unicode data files "
                           "(fetched from unicode.org unless --ucd-dir); exit 1 if they differ")
    ap.add_argument("--as-of", metavar="VERSION", default=UNICODE_VERSION, choices=VERSIONS,
                    help=f"with --print only: the table of another Unicode version "
                         f"({', '.join(VERSIONS[1:])}), to compare with")
    ap.add_argument("--ucd-dir", metavar="DIR",
                    help="with --verify-ucd: read DIR/<version>/<file name> and fetch nothing")
    ap.add_argument("--new-regex-version", action="store_true",
                    help=f"run although the installed regex is not {REGEX_VERSION}: "
                         f"the pin is being moved on purpose")
    args = ap.parse_args()
    if args.as_of != UNICODE_VERSION and not args.print:
        ap.error(f"--as-of is for --print: the header is Unicode {UNICODE_VERSION} and nothing else")
    if args.ucd_dir and not args.verify_ucd:
        ap.error("--ucd-dir is for --verify-ucd")

    package, whole = package_classes(args.new_regex_version)
    if args.check:
        sys.exit(1 if check(package, whole) else 0)
    if args.verify_ucd:
        sys.exit(1 if verify_ucd(package, whole, args.ucd_dir) else 0)
    text = render(package, whole, args.as_of)
    if args.print:
        sys.stdout.write(text)
        return
    # Written whole or not at all: a redirect would empty the header before a
    # refusal above could be printed.
    tmp = HEADER.with_suffix(".h.tmp")
    tmp.write_text(text)
    os.replace(tmp, HEADER)
    got = as_of(whole, UNICODE_VERSION)
    print(f"wrote {HEADER}  (Unicode {UNICODE_VERSION} from regex {package}: "
          + ", ".join(f"{len(got[n])} {p}" for n, p in CLASSES) + ")")


# Guarded so that an import only defines the functions. Without it, importing
# this file printed the whole table to stdout.
if __name__ == "__main__":
    main()
