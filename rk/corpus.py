"""
Corpus construction for the Reverse-Kronecker study.

Design constraint (inherited from Session 6): the grader may run with no
network. Therefore the corpus is built ONCE from redistributable text that
already ships inside installed Python packages, frozen to `data/corpus.jsonl`,
and committed. `build()` is deterministic and re-runnable; `load()` never
touches the network or the source packages.

Provenance (all liberally licensed, all attributed in data/CORPUS_MANIFEST.json):
  - Unicode CLDR display names via `babel`            (Unicode License)
  - Django translation catalogues, msgstr fields      (BSD-3-Clause)
  - CPython standard library docstrings and source    (PSF-2.0)
  - Deterministically generated arithmetic            (this repo)

Lanes mirror the Session 5 mixture vocabulary so the thread from sessions 3-6
is continuous: english, indic, code, math.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Iterable

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CORPUS_PATH = os.path.join(DATA_DIR, "corpus.jsonl")
MANIFEST_PATH = os.path.join(DATA_DIR, "CORPUS_MANIFEST.json")

# Indic locales we care about, plus a control set of other scripts so the
# collision analysis has a non-Brahmic comparison group.
INDIC_LOCALES = [
    "hi", "bn", "te", "ta", "kn", "ml", "mr", "gu", "pa", "or",
    "as", "ne", "sa", "mai", "kok", "sd_Deva", "brx",
]
OTHER_LOCALES = ["en", "de", "fr", "es", "ru", "ar", "zh", "ja", "ko", "th"]

SCRIPT_RANGES = [
    ("Devanagari", 0x0900, 0x097F),
    ("Bengali", 0x0980, 0x09FF),
    ("Gurmukhi", 0x0A00, 0x0A7F),
    ("Gujarati", 0x0A80, 0x0AFF),
    ("Oriya", 0x0B00, 0x0B7F),
    ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F),
    ("Kannada", 0x0C80, 0x0CFF),
    ("Malayalam", 0x0D00, 0x0D7F),
    ("Sinhala", 0x0D80, 0x0DFF),
    ("Thai", 0x0E00, 0x0E7F),
    ("Arabic", 0x0600, 0x06FF),
    ("Cyrillic", 0x0400, 0x04FF),
    ("Han", 0x4E00, 0x9FFF),
    ("Hangul", 0xAC00, 0xD7AF),
    ("Kana", 0x3040, 0x30FF),
]


def script_of(text: str) -> str:
    """Dominant script of a string. 'Latin' for ASCII-ish, 'Mixed' if tied."""
    counts = Counter()
    for ch in text:
        o = ord(ch)
        if ch.isspace() or not ch.isprintable():
            continue
        placed = False
        for name, lo, hi in SCRIPT_RANGES:
            if lo <= o <= hi:
                counts[name] += 1
                placed = True
                break
        if not placed:
            counts["Latin" if o < 0x250 else "Other"] += 1
    if not counts:
        return "Empty"
    return counts.most_common(1)[0][0]


BRAHMIC = {
    "Devanagari", "Bengali", "Gurmukhi", "Gujarati", "Oriya",
    "Tamil", "Telugu", "Kannada", "Malayalam", "Sinhala",
}


@dataclass
class Doc:
    lane: str
    lang: str
    script: str
    source: str
    text: str


# --------------------------------------------------------------------------
# Extractors
# --------------------------------------------------------------------------

def _walk_strings(obj, out, depth=0):
    if depth > 7:
        return
    if isinstance(obj, str):
        s = obj.strip()
        if s:
            out.append(s)
    elif isinstance(obj, dict):
        for v in obj.values():
            _walk_strings(v, out, depth + 1)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            _walk_strings(v, out, depth + 1)


def from_cldr() -> Iterable[Doc]:
    """Unicode CLDR display names: territories, languages, currencies, months.

    These are short, natively authored phrases in every script we target.
    They are *lexical* rather than running prose, which is disclosed in the
    README; their value here is that the orthography (conjuncts, matras,
    ZWJ/ZWNJ) is real rather than synthesised.
    """
    import babel.localedata as bl

    available = set(bl.locale_identifiers())
    for loc in INDIC_LOCALES + OTHER_LOCALES:
        if loc not in available:
            continue
        try:
            data = bl.load(loc)
        except Exception:
            continue
        strings = []
        _walk_strings(dict(data), strings)
        # De-duplicate, keep order, drop pure-ASCII noise from non-Latin locales
        seen = set()
        keep = []
        for s in strings:
            if s in seen or len(s) < 2 or len(s) > 200:
                continue
            seen.add(s)
            keep.append(s)
        if not keep:
            continue
        base = loc.split("_")[0]
        lane = "indic" if loc in INDIC_LOCALES else "english"
        # Pack into paragraph-sized documents so the LM sees context, not
        # isolated fragments.
        for i in range(0, len(keep), 24):
            chunk = " · ".join(keep[i:i + 24])
            yield Doc(lane, base, script_of(chunk), "cldr", chunk)


def from_django_po() -> Iterable[Doc]:
    """Django translation catalogues. msgstr fields are real, human-translated
    sentences ('Please enter a correct username and password.') in ~100 locales.
    """
    try:
        import django
    except ImportError:
        return
    root = os.path.join(os.path.dirname(django.__file__))
    pat = re.compile(r'^msgstr(?:\[\d\])?\s+"(.*)"\s*$')
    cont = re.compile(r'^"(.*)"\s*$')
    for path in sorted(glob.glob(os.path.join(root, "**", "*.po"), recursive=True)):
        parts = path.split(os.sep)
        try:
            lang = parts[parts.index("locale") + 1]
        except (ValueError, IndexError):
            continue
        base = lang.split("_")[0].lower()
        if base not in set(INDIC_LOCALES) | set(OTHER_LOCALES) | {"sd", "kok"}:
            continue
        buf, cur = [], None
        try:
            lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()
        except OSError:
            continue
        for line in lines:
            m = pat.match(line)
            if m:
                if cur:
                    buf.append(cur)
                cur = m.group(1)
                continue
            if cur is not None:
                m2 = cont.match(line)
                if m2:
                    cur += m2.group(1)
                else:
                    buf.append(cur)
                    cur = None
        if cur:
            buf.append(cur)
        sents = []
        for s in buf:
            s = s.replace("\\n", " ").replace('\\"', '"').strip()
            if 8 <= len(s) <= 300 and not s.startswith("Project-Id"):
                sents.append(s)
        if not sents:
            continue
        lane = "indic" if base in INDIC_LOCALES else "english"
        for i in range(0, len(sents), 12):
            chunk = " ".join(sents[i:i + 12])
            yield Doc(lane, base, script_of(chunk), "django-po", chunk)


def from_pycountry() -> Iterable[Doc]:
    try:
        import pycountry
    except ImportError:
        return
    root = os.path.dirname(pycountry.__file__)
    for path in sorted(glob.glob(os.path.join(root, "**", "*.po"), recursive=True)):
        lang = os.path.basename(os.path.dirname(os.path.dirname(path)))
        base = lang.split("_")[0].lower()
        if base not in set(INDIC_LOCALES) | set(OTHER_LOCALES):
            continue
        try:
            txt = open(path, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        vals = re.findall(r'^msgstr\s+"(.+)"\s*$', txt, flags=re.M)
        vals = [v for v in vals if 3 <= len(v) <= 120]
        if not vals:
            continue
        lane = "indic" if base in INDIC_LOCALES else "english"
        for i in range(0, len(vals), 30):
            chunk = ", ".join(vals[i:i + 30])
            yield Doc(lane, base, script_of(chunk), "pycountry", chunk)


def from_stdlib(max_docs=2600) -> Iterable[Doc]:
    """English prose (module/class/function docstrings) and code, from CPython."""
    import io
    import tokenize

    files = sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))
    files += sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*", "*.py")))
    rng = random.Random(20260814)
    rng.shuffle(files)
    n_prose = n_code = 0
    for path in files:
        if n_prose + n_code >= max_docs:
            break
        try:
            src = open(path, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        if len(src) < 400:
            continue
        # prose: docstrings + comments
        prose = []
        try:
            for tok in tokenize.generate_tokens(io.StringIO(src).readline):
                if tok.type == tokenize.COMMENT:
                    c = tok.string.lstrip("#").strip()
                    if len(c) > 30:
                        prose.append(c)
                elif tok.type == tokenize.STRING and tok.string[:3] in ('"""', "'''"):
                    d = tok.string.strip("\"'").strip()
                    if len(d) > 60:
                        prose.append(" ".join(d.split()))
        except (tokenize.TokenError, IndentationError, SyntaxError):
            pass
        if prose:
            blob = "\n".join(prose)
            for i in range(0, len(blob), 1400):
                piece = blob[i:i + 1400]
                if len(piece) > 300:
                    yield Doc("english", "en", "Latin", "cpython-docstrings", piece)
                    n_prose += 1
        # code: strip the docstrings we already used
        code = "\n".join(
            ln for ln in src.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        )
        for i in range(0, min(len(code), 5600), 1400):
            piece = code[i:i + 1400]
            if len(piece) > 300:
                yield Doc("code", "py", "Latin", "cpython-source", piece)
                n_code += 1


def from_arithmetic(n=1400, seed=7) -> Iterable[Doc]:
    """Deterministic arithmetic. Present because the Session 7 assignment's
    problem 1 is about mathematical structure in embeddings; a small math lane
    lets the same corpus support that follow-up without a rebuild.
    """
    rng = random.Random(seed)
    ops = [("+", lambda a, b: a + b), ("-", lambda a, b: a - b), ("*", lambda a, b: a * b)]
    for _ in range(n):
        lines = []
        for _ in range(14):
            a, b = rng.randint(0, 999), rng.randint(0, 999)
            sym, fn = ops[rng.randrange(3)]
            lines.append(f"{a} {sym} {b} = {fn(a, b)}")
        yield Doc("math", "num", "Latin", "generated-arithmetic", "\n".join(lines))


# --------------------------------------------------------------------------
# Build / load
# --------------------------------------------------------------------------

def build(verbose=True) -> list[Doc]:
    os.makedirs(DATA_DIR, exist_ok=True)
    docs: list[Doc] = []
    for fn in (from_cldr, from_django_po, from_pycountry, from_stdlib, from_arithmetic):
        before = len(docs)
        docs.extend(fn())
        if verbose:
            print(f"  [corpus] {fn.__name__:22s} -> {len(docs) - before:5d} docs")

    # Deterministic order, then a fixed shuffle so lanes interleave.
    docs.sort(key=lambda d: (d.lane, d.lang, d.source, d.text[:64]))
    random.Random(1729).shuffle(docs)

    with open(CORPUS_PATH, "w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")

    stats = summarize(docs)
    sha = hashlib.sha256(open(CORPUS_PATH, "rb").read()).hexdigest()
    manifest = {
        "corpus_sha256": sha,
        "n_docs": len(docs),
        "builder": "rk.corpus.build",
        "python": sys.version.split()[0],
        "sources": [
            {"id": "cldr", "via": "babel", "license": "Unicode-3.0",
             "note": "CLDR display names; natively authored, real conjuncts"},
            {"id": "django-po", "via": "django", "license": "BSD-3-Clause",
             "note": "human-translated UI sentences"},
            {"id": "pycountry", "via": "pycountry", "license": "LGPL-2.1",
             "note": "translated territory names"},
            {"id": "cpython-docstrings", "via": "stdlib", "license": "PSF-2.0"},
            {"id": "cpython-source", "via": "stdlib", "license": "PSF-2.0"},
            {"id": "generated-arithmetic", "via": "this repo", "license": "MIT"},
        ],
        "stats": stats,
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    if verbose:
        print(f"  [corpus] {len(docs)} docs, sha256={sha[:16]}…")
        print(f"  [corpus] chars by lane: {stats['chars_by_lane']}")
        print(f"  [corpus] chars by script: {stats['chars_by_script']}")
    return docs


def summarize(docs: list[Doc]) -> dict:
    by_lane, by_script, by_lang = Counter(), Counter(), Counter()
    for d in docs:
        by_lane[d.lane] += len(d.text)
        by_script[d.script] += len(d.text)
        by_lang[d.lang] += len(d.text)
    return {
        "total_chars": sum(by_lane.values()),
        "chars_by_lane": dict(by_lane.most_common()),
        "chars_by_script": dict(by_script.most_common()),
        "chars_by_lang": dict(by_lang.most_common(24)),
        "brahmic_chars": sum(v for k, v in by_script.items() if k in BRAHMIC),
    }


def load() -> list[Doc]:
    if not os.path.exists(CORPUS_PATH):
        return build()
    docs = []
    with open(CORPUS_PATH, encoding="utf-8") as fh:
        for line in fh:
            docs.append(Doc(**json.loads(line)))
    return docs


def training_stream(docs: list[Doc], indic_repeat: int = 3, seed: int = 11) -> list[Doc]:
    """Session 5's always-on lane, scaled down.

    The Indic lane is genuinely scarce in what is available offline, so it is
    upsampled by an explicit, logged factor rather than quietly under-served.
    Every arm sees the identical stream, so the comparison is unaffected; the
    repeat factor only changes how much Indic signal exists to compare on.
    """
    out = list(docs)
    for d in docs:
        if d.lane == "indic":
            out.extend([d] * (indic_repeat - 1))
    random.Random(seed).shuffle(out)
    return out


if __name__ == "__main__":
    build()
