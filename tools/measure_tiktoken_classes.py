#!/usr/bin/env python3
"""Read the classes of the split pattern off tiktoken itself, one code point at
a time, and compare them with src/unicode_tables.h.

Why. The table is Unicode 15.0.0 because that is the version the reference
tokenizer of the Llama 3 family classed by (tools/gen_unicode_tables.py, at
UNICODE_VERSION). That was argued from sources and release dates. This script
is the measurement: it runs the pinned tiktoken on the published pattern and
asks it the three questions tests/test_tokenizer.c asks the engine.

NOT part of `make`, of any gate, or of requirements.txt. tiktoken is not a
dependency of this repository and must not become one: it is code from the
network, installed into a throwaway environment for this one reading and run
with no network. Nothing here imports the repository's Python or its .venv.

The environment that was measured (2026-12-26, macOS arm64, CPython 3.10.0).
Two wheels, each fetched by its URL from PyPI's JSON and held to its SHA-256
(https://pypi.org/pypi/tiktoken/0.4.0/json, https://pypi.org/pypi/regex/2026.9.3/json):

    D=<a new empty folder outside the repository>; mkdir -p $D/wheels $D/cache
    cd $D/wheels
    curl -sSO https://files.pythonhosted.org/packages/db/4a/e264d72875dcf8b286174d6657d7c1b7ea43011d993e38918c79e0e92703/tiktoken-0.4.0-cp310-cp310-macosx_11_0_arm64.whl
    curl -sSO https://files.pythonhosted.org/packages/a7/b1/a35c61819ddd788bca7dc7a1be48a6bf5456044e3bb681553a15611879a3/regex-2026.9.3-cp310-cp310-macosx_11_0_arm64.whl
    cat > $D/requirements.txt <<EOF
    tiktoken==0.4.0 --hash=sha256:450d504892b3ac80207700266ee87c932df8efea54e05cefe8613edc963c1285
    regex==2026.9.3 --hash=sha256:05e9f7d16b42686fb38b1702071a7359469ba89e9d516e2ba5228e077dcac524
    EOF
    python3.10 -I -m venv $D/venv
    PIP_CACHE_DIR=$D/cache $D/venv/bin/python -I -m pip install --no-index \\
        --find-links $D/wheels --require-hashes --no-deps --only-binary :all: \\
        -r $D/requirements.txt
    sandbox-exec -p '(version 1)(allow default)(deny network*)' \\
        $D/venv/bin/python -I -B tools/measure_tiktoken_classes.py

`regex` is there because tiktoken/core.py imports it; it takes no part in the
split, which is done in the compiled half (_tiktoken) by the Rust crates
fancy-regex and regex. Its wheel is the one requirements.lock already names.
tiktoken also declares `requests`, used only by tiktoken/load.py to download
vocabularies; it is left out, so that file cannot even be imported, and
tiktoken.get_encoding is never called. Another platform or Python is another
wheel with another hash, and another binary: the script prints the SHA-256 of
the compiled half and the crate versions written in it, so that a result always
says what was measured. sandbox-exec is macOS; elsewhere, cut the network some
other way.

How a class is read. tiktoken gives token ids, not pieces. But a piece that is
itself a token becomes exactly that one token (src/lib.rs of tiktoken 0.4.0,
_encode_ordinary_native), so the vocabulary given to tiktoken.Encoding here is
the 256 bytes and every prefix of every text asked. Whatever the first piece
is, it is a prefix of the text and so one token, and the length of the first
token is the length of the first piece: what tc_tok_next_piece returns. The
script checks on every text that the tokens add up to the text, and first of
all that texts with a known split come out with it.

What is asked, for each of the 1,112,064 scalar values c (the 2,048 surrogates
are not scalar values, cannot be in a UTF-8 text, and are left out):

    the three probes of tests/test_tokenizer.c (class_shown)
      "a" c            one piece  <=>  c is a letter       \\p{L}
      "1" c            one piece  <=>  c is a number       \\p{N}
      "\\t" c "\\n"      one piece  <=>  c is whitespace     \\s
    three more, for the constructs the pattern builds from those
      "!!" c           one piece  <=>  c is of no class, or \\r or \\n   [^\\s\\p{L}\\p{N}]
      c "a"            one piece  <=>  c is no number, not \\r, not \\n   [^\\r\\n\\p{L}\\p{N}]
      "\\t\\t" c         first piece is one tab  <=>  c is not whitespace   \\S
    and for every letter, the contraction suffixes, as section_classes does
      "'" c "a", "'" x c "a" for x in rRvVlL, "'" c y "a" for y in eElL

Then the classes are compared with the ranges of src/unicode_tables.h, code
point by code point; with the code points assigned after the table's version
(the LATER list of tools/gen_unicode_tables.py, read as text); and, with
--ucd-dir DIR, with the public Unicode data files of every version found in
DIR/<version>/ (DerivedGeneralCategory.txt, PropList.txt), which shows which
Unicode version the binary carries.

    <env>/bin/python -I tools/measure_tiktoken_classes.py
    <env>/bin/python -I tools/measure_tiktoken_classes.py --ucd-dir DIR --dump FILE
    <env>/bin/python -I tools/measure_tiktoken_classes.py --header OTHER.h   # a control
    <env>/bin/python -I tools/measure_tiktoken_classes.py --other-version    # not 0.4.0

Exit 0 when tiktoken's classes equal the header's on every code point and every
check of the reading holds; 1 otherwise. MEASURED on an M1, 2026-12-26: 34 to
37 s, under 0.6 GB; exit 0 with 0 differences on src/unicode_tables.h, exit 1
with 622 on the table of --print --as-of 15.1.0.
"""
import argparse
import ast
import hashlib
import importlib.metadata
import platform
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIKTOKEN_VERSION = "0.4.0"      # the pin of the Llama 3 reference code (its requirements.txt)

# The published llama-bpe pattern, the pat_str of the Llama 3 reference
# tokenizer. The same text as PATTERN in tools/gen_lm_fixtures.py; checked below.
PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
           r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

MAX_CP = 0x110000
NAMES = ("other", "letter", "number", "space")
HEADER_ARRAYS = {"uc_letter": 1, "uc_number": 2, "uc_space": 3}

# Texts whose split follows from the pattern alone, whatever the Unicode
# version: the reading has to return these before it is believed.
KNOWN = (
    ("Hello world", ["Hello", " world"]),
    ("12345", ["123", "45"]),
    ("it's", ["it", "'s"]),
    ("a  b", ["a", " ", " b"]),
    ("x\t\n\ny", ["x", "\t\n\n", "y"]),
    ("!!\n\na1", ["!!\n\n", "a", "1"]),
    ("'LL'Re", ["'LL", "'Re"]),
    ("\t\t.", ["\t", "\t", "."]),
)
# What the first alternative means with ASCII and the long s: 's 't 'm 'd in
# either case, U+017F for s; 're 've 'll in every mix of cases.
SUFFIX1 = sorted(ord(c) for c in "sStTmMdD\u017f")
SUFFIX2 = sorted((ord(x), ord(y)) for a, b in ("re", "ve", "ll")
                 for x in (a, a.upper()) for y in (b, b.upper()))
FIRST, SECOND = "rRvVlL", "eElL"


def stop(msg):
    sys.exit("ABORT: " + msg)


class Reader:
    """tiktoken on the pattern, with a vocabulary that makes the first piece of
    each of the given texts visible: the bytes, and every prefix of every text."""

    def __init__(self, tiktoken, texts):
        ranks = {bytes([b]): b for b in range(256)}
        for t in texts:
            raw = t.encode("utf-8")
            for k in range(2, len(raw) + 1):
                if raw[:k] not in ranks:
                    ranks[raw[:k]] = len(ranks)
        self.size = [len(tok) for tok in ranks]          # by rank: insertion order
        self.enc = tiktoken.Encoding("probe", pat_str=PATTERN, mergeable_ranks=ranks,
                                     special_tokens={})
        self.asked = 0

    def first(self, text):
        """The length in bytes of the first piece of a text given to __init__."""
        ids = self.enc.encode_ordinary(text)
        size = self.size
        if sum(size[i] for i in ids) != len(text.encode("utf-8")):
            stop(f"the tokens of {text!r} do not add up to the text; the reading is wrong")
        self.asked += 1
        return size[ids[0]]

    def whole(self, text):
        """Is the text one piece?"""
        return self.first(text) == len(text.encode("utf-8"))


def check_reading(tiktoken):
    """The texts of KNOWN, piece by piece. Returns the number that came out wrong."""
    bad = 0
    for text, want in KNOWN:
        tails = [text[i:] for i in range(len(text))]
        r = Reader(tiktoken, tails)
        got, rest = [], text
        while rest:
            n = r.first(rest)
            piece = rest.encode("utf-8")[:n].decode("utf-8")
            got.append(piece)
            rest = rest[len(piece):]
        if got != want:
            bad += 1
            print(f"  the reading is WRONG on {text!r}: {got!r}, and the pattern says {want!r}")
    print(f"  the reading on {len(KNOWN)} texts with a known split: "
          + ("as the pattern says" if bad == 0 else f"{bad} WRONG"))
    return bad


def measure(tiktoken, block):
    """cls[c] for every code point (0 other, 1 letter, 2 number, 3 whitespace;
    surrogates 0 and not asked), the contraction suffixes, and the counts of
    the checks that did not hold."""
    cls = bytearray(MAX_CP)
    one, two = [], set()
    wrong = {"more than one class": 0, r"[^\s\p{L}\p{N}]": 0, r"[^\r\n\p{L}\p{N}]": 0, r"\S": 0,
             "a suffix probe split some other way": 0}
    shown = 0
    asked = readers = 0
    for lo in range(0, MAX_CP, block):
        chars = [chr(c) for c in range(lo, min(lo + block, MAX_CP)) if not 0xD800 <= c <= 0xDFFF]
        if not chars:
            continue
        texts = [t for ch in chars for t in ("a" + ch, "1" + ch, "\t" + ch + "\n",
                                             "!!" + ch, ch + "a", "\t\t" + ch)]
        r = Reader(tiktoken, texts)
        readers += 1
        letters = []
        for ch in chars:
            c = ord(ch)
            hit = [r.whole("a" + ch), r.whole("1" + ch), r.whole("\t" + ch + "\n")]
            k = hit.index(True) + 1 if True in hit else 0
            cls[c] = k
            if sum(hit) > 1:
                wrong["more than one class"] += 1
            if k == 1:
                letters.append(ch)
            newline = ch in "\r\n"
            n = len(ch.encode("utf-8"))
            checks = (
                (r"[^\s\p{L}\p{N}]", r.first("!!" + ch), 2 + n if k == 0 or newline else 2),
                (r"[^\r\n\p{L}\p{N}]", r.first(ch + "a"), n if k == 2 or newline else n + 1),
                (r"\S", r.first("\t\t" + ch), 2 + n if k == 3 else 1),
            )
            for what, got, want in checks:
                if got != want:
                    wrong[what] += 1
                    if shown < 8:
                        shown += 1
                        print(f"  U+{c:04X} is {NAMES[k]} by the three probes, but {what} "
                              f"gives a first piece of {got} bytes, not {want}")
        asked += r.asked
        if not letters:
            continue
        texts = [t for ch in letters for t in
                 ["'" + ch + "a"] + ["'" + x + ch + "a" for x in FIRST]
                 + ["'" + ch + y + "a" for y in SECOND]]
        r = Reader(tiktoken, texts)
        readers += 1
        for ch in letters:
            pairs = [("", ch)] + [(x, ch) for x in FIRST] + [(ch, y) for y in SECOND]
            single = False
            for x, y in pairs:
                body = len(("'" + x + y).encode("utf-8"))
                got = r.first("'" + x + y + "a")
                if got == body:
                    if x == "":
                        one.append(ord(y))
                        single = True
                    else:
                        two.add((ord(x), ord(y)))
                # Not a suffix: the letters after the apostrophe run on to the
                # "a", unless the first of them is a suffix by itself.
                elif got != (len(("'" + ch).encode("utf-8")) if single and x == ch
                             else body + 1):
                    wrong["a suffix probe split some other way"] += 1
        asked += r.asked
    return cls, one, sorted(two), wrong, asked, readers


def ranges(cps):
    out = []
    for c in cps:
        if out and out[-1][1] == c - 1:
            out[-1][1] = c
        else:
            out.append([c, c])
    return out


def show(rs, limit=24):
    s = " ".join(f"U+{lo:04X}" if lo == hi else f"U+{lo:04X}..U+{hi:04X}" for lo, hi in rs[:limit])
    return s + (f" ... ({len(rs) - limit} more ranges)" if len(rs) > limit else "")


def header_classes(path):
    """(version named, cls[c]) of a header written by tools/gen_unicode_tables.py."""
    text = path.read_text()
    m = re.search(r'#define UC_TABLES_UNICODE "([^"]+)"', text)
    cls = bytearray(MAX_CP)
    for name, k in HEADER_ARRAYS.items():
        body = text.split(f"static const uc_range_t {name}[] = {{")[1].split("};")[0]
        for lo, hi in re.findall(r"\{0x([0-9A-F]+),0x([0-9A-F]+)\}", body):
            for c in range(int(lo, 16), int(hi, 16) + 1):
                if cls[c]:
                    stop(f"{path}: U+{c:04X} is in two classes")
                cls[c] = k
    return (m.group(1) if m else "?"), cls


def later_list():
    """LATER of tools/gen_unicode_tables.py, read as text and not imported:
    (lo, hi, version) of every code point assigned after the table's version."""
    src = (ROOT / "tools" / "gen_unicode_tables.py").read_text()
    body = src.split("\nLATER = (\n")[1].split("\n)\n")[0]
    return [(int(lo, 16), int(hi, 16), v)
            for lo, hi, v in re.findall(r'\(0x([0-9A-F]+), 0x([0-9A-F]+), "([0-9.]+)"\)', body)]


def ucd_rows(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            f = [x.strip() for x in line.split(";")]
            lo, _, hi = f[0].partition("..")
            yield int(lo, 16), int(hi or lo, 16), f[1]


def ucd_classes(folder):
    """cls[c] by the data files of one Unicode version: general category L*
    and N*, and the property White_Space."""
    cls = bytearray(MAX_CP)
    for lo, hi, gc in ucd_rows(folder / "DerivedGeneralCategory.txt"):
        k = {"L": 1, "N": 2}.get(gc[0], 0)
        if k:
            cls[lo:hi + 1] = bytes([k]) * (hi - lo + 1)
    for lo, hi, prop in ucd_rows(folder / "PropList.txt"):
        if prop == "White_Space":
            cls[lo:hi + 1] = bytes([3]) * (hi - lo + 1)
    return cls


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def binary(tiktoken):
    """The compiled half: its file, its SHA-256, and the versions of the crates
    the split runs on, as the paths left in it name them."""
    so = Path(tiktoken._tiktoken.__file__)
    data = so.read_bytes()
    crates = {}
    for name in (b"fancy-regex", b"regex", b"regex-syntax"):
        found = set(re.findall(rb"/" + re.escape(name) + rb"-(\d+\.\d+\.\d+)/", data))
        crates[name.decode()] = ", ".join(sorted(v.decode() for v in found)) or "not named"
    return so.name, hashlib.sha256(data).hexdigest(), crates


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--header", type=Path, default=ROOT / "src" / "unicode_tables.h",
                    help="the table to compare with (default: src/unicode_tables.h)")
    ap.add_argument("--ucd-dir", type=Path, metavar="DIR",
                    help="also compare with the Unicode data files of every DIR/<version>/")
    ap.add_argument("--dump", type=Path, metavar="FILE",
                    help="write the classes tiktoken showed, as ranges")
    ap.add_argument("--other-version", action="store_true",
                    help=f"measure the installed tiktoken although it is not {TIKTOKEN_VERSION}")
    ap.add_argument("--block", type=int, default=0x4000, metavar="N",
                    help="code points per vocabulary (default 16384)")
    args = ap.parse_args()

    fixture = (ROOT / "tools" / "gen_lm_fixtures.py").read_text()
    m = re.search(r"^PATTERN = (\(.*?\))\n", fixture, re.S | re.M)
    if m is None or ast.literal_eval(m.group(1)) != PATTERN:
        stop("PATTERN here is not PATTERN of tools/gen_lm_fixtures.py; one of them moved.")

    import tiktoken
    version = importlib.metadata.version("tiktoken")
    if version != TIKTOKEN_VERSION and not args.other_version:
        stop(f"tiktoken {version} is installed; the reference is {TIKTOKEN_VERSION} "
             f"(--other-version measures it all the same).")
    if "requests" in sys.modules or "tiktoken.load" in sys.modules:
        stop("the downloading half of tiktoken was imported; this script must not need it.")
    so, digest, crates = binary(tiktoken)
    print(f"tiktoken {version}, {platform.python_implementation()} {platform.python_version()}, "
          f"{platform.system()} {platform.machine()}")
    print(f"  {so}\n  SHA-256 {digest}")
    print("  crates named in it: " + ", ".join(f"{k} {v}" for k, v in crates.items()))

    bad = check_reading(tiktoken)
    if bad:
        stop("the reading does not return known splits; nothing was measured.")

    cls, one, two, wrong, asked, readers = measure(tiktoken, args.block)
    count = [cls.count(bytes([k])) for k in range(4)]
    count[0] -= 0x800                                    # the surrogates were not asked
    scalars = MAX_CP - 0x800
    print(f"  {scalars:,} scalar values asked, {asked:,} texts, {readers} vocabularies")
    print(f"  tiktoken shows: {count[1]:,} letters, {count[2]:,} numbers, {count[3]} whitespace, "
          f"{count[0]:,} of no class")
    for what, n in wrong.items():
        print(f"  check, {what}: {n}" if what[0] == "a" or what[0] == "m"
              else f"  check, {what} against the three probes: {n} code points differ")
        bad += n
    suffix_ok = one == SUFFIX1 and two == SUFFIX2
    bad += not suffix_ok
    print(f"  contraction suffixes: {len(one)} of one letter ("
          + " ".join(f"U+{c:04X}" for c in one) + f"), {len(two)} of two; "
          + ("the 9 + 12 the pattern means" if suffix_ok else "NOT the 9 + 12 the pattern means"))

    named, table = header_classes(args.header)
    tcount = [table.count(bytes([k])) for k in range(4)]
    print(f"{args.header.name} (says Unicode {named}): {tcount[1]:,} letters, {tcount[2]:,} "
          f"numbers, {tcount[3]} whitespace")
    differ = 0
    for a in range(4):
        for b in range(4):
            if a == b:
                continue
            cps = [c for c in range(MAX_CP) if table[c] == a and cls[c] == b
                   and not 0xD800 <= c <= 0xDFFF]
            if cps:
                differ += len(cps)
                print(f"  {NAMES[a]} in the header, {NAMES[b]} to tiktoken: {len(cps):,} code points")
                print("    " + show(ranges(cps)))
    surrogates = sum(1 for c in range(0xD800, 0xE000) if table[c])
    if surrogates:
        differ += surrogates
        print(f"  {surrogates} surrogates have a class in the header")
    print(f"  differences on {scalars:,} scalar values: {differ}")

    later = later_list()
    by_version = {}
    for lo, hi, v in later:
        by_version.setdefault(v, []).extend(range(lo, hi + 1))
    print(f"code points assigned after Unicode {named} (LATER of tools/gen_unicode_tables.py: "
          f"{sum(len(v) for v in by_version.values()):,} in {len(later)} ranges):")
    for v in sorted(by_version, key=lambda s: tuple(int(x) for x in s.split("."))):
        got = [sum(1 for c in by_version[v] if cls[c] == k) for k in range(4)]
        print(f"  assigned in {v}: {len(by_version[v]):6,}   to tiktoken {got[1]:,} letters, "
              f"{got[2]:,} numbers, {got[3]} whitespace, {got[0]:,} of no class")

    if args.ucd_dir:
        print(f"against the public data files in {args.ucd_dir.name}/<version>/ "
              f"(code points classed differently):")
        folders = sorted((d for d in args.ucd_dir.iterdir()
                          if (d / "DerivedGeneralCategory.txt").is_file()
                          and (d / "PropList.txt").is_file()),
                         key=lambda d: tuple(int(x) for x in d.name.split(".")))
        for d in folders:
            want = ucd_classes(d)
            n = [sum(1 for c in range(MAX_CP) if (want[c] == k) != (cls[c] == k)
                     and not 0xD800 <= c <= 0xDFFF) for k in (1, 2, 3)]
            print(f"  Unicode {d.name:7s} letters {n[0]:6,}  numbers {n[1]:4,}  whitespace {n[2]}"
                  f"   (SHA-256 of its DerivedGeneralCategory.txt "
                  f"{sha256(d / 'DerivedGeneralCategory.txt')[:16]}, PropList.txt "
                  f"{sha256(d / 'PropList.txt')[:16]})")

    if args.dump:
        lines = [f"{NAMES[k]} {lo:04X}..{hi:04X}" for k in (1, 2, 3)
                 for lo, hi in ranges([c for c in range(MAX_CP) if cls[c] == k])]
        args.dump.write_text("\n".join(lines) + "\n")
        print(f"wrote {args.dump} ({len(lines)} ranges, SHA-256 {sha256(args.dump)})")

    ok = differ == 0 and bad == 0
    print(f"tiktoken {version} " + ("EQUALS" if differ == 0 else "DOES NOT equal")
          + f" {args.header.name} (Unicode {named}) on all {scalars:,} scalar values"
          + ("" if bad == 0 else f"; {bad} checks of the reading did not hold"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
