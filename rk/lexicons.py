"""
Real word lists, used to build a vocabulary at V5's actual scale.

Session 7 §8 closes with an instruction, not a suggestion: "take the V5
vocabulary, encode every token, and count the collisions per script... The
assignment asks you to produce that count." That count cannot be produced on a
toy vocabulary of short subwords, because the phenomenon is a property of the
*byte-length distribution* of the vocabulary. So we build a vocabulary whose
length distribution is real, from spell-checker dictionaries that ship with the
distribution and are available with no network.

Sources and licences (recorded in data/LEXICON_MANIFEST.json):
  hunspell-hi, -bn, -gu, -ml, -te   Indic dictionaries        GPL/LGPL/MPL
  aspell-ta, -kn, -mr, -or, -pa     Indic dictionaries        GPL
  hunspell-en_US                    English                   LGPL/BSD-ish

Only derived artefacts (a vocabulary and its statistics) are committed; the
upstream licence texts are copied into data/thirdparty/ alongside them.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
from collections import Counter

from .corpus import script_of

HUNSPELL_DIR = "/usr/share/hunspell"
ASPELL_LANGS = ["ta", "kn", "mr", "or", "pa"]

LANG_OF_DIC = {
    "hi_IN": "hi", "bn_IN": "bn", "bn_BD": "bn", "gu_IN": "gu",
    "ml_IN": "ml", "te_IN": "te", "en_US": "en",
}


def _clean(w: str) -> str:
    w = w.split("/")[0].strip()
    return w


def from_hunspell() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for path in sorted(glob.glob(os.path.join(HUNSPELL_DIR, "*.dic"))):
        stem = os.path.basename(path)[:-4]
        lang = LANG_OF_DIC.get(stem)
        if lang is None or lang in out:
            continue
        try:
            lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()
        except OSError:
            continue
        words = [_clean(l) for l in lines[1:]]
        words = [w for w in words if w and not w.isdigit()]
        if words:
            out[lang] = words
    return out


def from_aspell() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for lang in ASPELL_LANGS:
        try:
            res = subprocess.run(["aspell", "-d", lang, "dump", "master"],
                                 capture_output=True, timeout=180)
        except (OSError, subprocess.TimeoutExpired):
            continue
        words = [w for w in res.stdout.decode("utf-8", "ignore").split() if w]
        if len(words) > 500:
            out[lang] = words
    return out


def all_lexicons() -> dict[str, list[str]]:
    lex = from_hunspell()
    for k, v in from_aspell().items():
        lex.setdefault(k, v)
    return lex


def lexicon_stats(lex: dict[str, list[str]]) -> dict:
    stats = {}
    for lang, words in sorted(lex.items()):
        lens = sorted(len(w.encode("utf-8")) for w in words)
        n = len(lens)
        sc = Counter(script_of(w) for w in words[:4000]).most_common(1)[0][0]
        stats[lang] = {
            "script": sc,
            "n_words": n,
            "mean_bytes": round(sum(lens) / n, 2),
            "p50_bytes": lens[n // 2],
            "p90_bytes": lens[int(0.9 * n)],
            "max_bytes": lens[-1],
            "frac_over_32B": round(sum(1 for x in lens if x > 32) / n, 4),
            "frac_over_64B": round(sum(1 for x in lens if x > 64) / n, 4),
        }
    return stats


def write_manifest(lex: dict[str, list[str]], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({
            "sources": {
                "hunspell": {"pkgs": ["hunspell-hi", "hunspell-bn", "hunspell-gu",
                                      "hunspell-ml", "hunspell-te", "hunspell-en-us"],
                             "licence": "GPL-2.0 / LGPL-2.1 / MPL-1.1 (per package)"},
                "aspell": {"pkgs": [f"aspell-{l}" for l in ASPELL_LANGS],
                           "licence": "GPL-2.0"},
            },
            "note": "word lists are used to derive a vocabulary and its statistics; "
                    "only derived artefacts are committed",
            "stats": lexicon_stats(lex),
        }, fh, indent=2, ensure_ascii=False)
