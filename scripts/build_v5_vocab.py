"""
Build vocabularies at V5's actual scale, so the collision count Session 7 asks
for is measured on a realistic byte-length distribution rather than on a toy.

Two constructions, deliberately bracketing the truth:

  words   131,072 whole word forms drawn from real dictionaries with an
          India-first allocation. This is the *long-token* regime: the tail a
          large Brahmic vocabulary actually reaches, and an upper bound on
          collision rate at fixed V.

  bpe-N   BPE trained on the same material to N merges. This is the
          *short-token* regime. Running it at several N measures how mean token
          length grows with log V, which is what lets us say where a 131,072
          vocabulary sits between the two bounds instead of assuming.

Allocation follows the cohort's 40B India-first note: the vocabulary is a
budget, and spending it across scripts is the sovereign decision.
"""

from __future__ import annotations

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rk.corpus import load, script_of, training_stream
from rk.lexicons import all_lexicons, write_manifest
from rk.tokenizer import BPETokenizer, pre_tokenize

DATA = "data"
TARGET = 131_072

# India-first allocation, echoing the 40B strategy note: Indic scripts get the
# majority of the budget because their reducible fertility headroom is where
# extra vocabulary actually buys something.
ALLOC = {
    "ml": 0.115, "te": 0.115, "bn": 0.105, "gu": 0.095, "kn": 0.085,
    "mr": 0.075, "hi": 0.075, "ta": 0.055, "pa": 0.020, "or": 0.020,
    "en": 0.180, "code": 0.060,
}


def build_word_vocab(seed: int = 5) -> tuple[list[str], list[str], list[str]]:
    rng = random.Random(seed)
    lex = all_lexicons()
    write_manifest(lex, os.path.join(DATA, "LEXICON_MANIFEST.json"))
    print("  lexicons:", {k: len(v) for k, v in sorted(lex.items())})

    docs = load()
    code_words = []
    for d in docs:
        if d.lane == "code":
            code_words.extend(pre_tokenize(d.text))
    code_words = sorted({w.strip() for w in code_words if w.strip()})

    vocab, langs = [], []
    for lang, share in ALLOC.items():
        want = int(TARGET * share)
        if lang == "code":
            pool = code_words
        else:
            pool = lex.get(lang, [])
        pool = sorted(set(pool))
        if not pool:
            print(f"  ! no lexicon for {lang}, its {want} slots go unfilled")
            continue
        take = pool if len(pool) <= want else rng.sample(pool, want)
        vocab.extend(take)
        langs.extend([lang] * len(take))
        print(f"  {lang:5s} want={want:6d} have={len(pool):7d} took={len(take):6d}")

    seen, V, LG = set(), [], []
    for w, l in zip(vocab, langs):
        if w in seen:
            continue
        seen.add(w)
        V.append(w)
        LG.append(l)
    scripts = [script_of(w) for w in V]
    return V, scripts, LG


def build_bpe_vocab(size: int, seed: int = 5):
    lex = all_lexicons()
    docs = load()
    texts = [d.text for d in training_stream(docs, indic_repeat=3, seed=seed)]
    rng = random.Random(seed)
    for lang, words in sorted(lex.items()):
        take = words if len(words) <= 60000 else rng.sample(words, 60000)
        for i in range(0, len(take), 200):
            texts.append(" ".join(take[i:i + 200]))
    tk = BPETokenizer().train(texts, vocab_size=size, min_freq=2)
    tk.save(os.path.join(DATA, f"tokenizer_lex{size}.json"))
    return tk


def save(name: str, vocab, scripts, langs):
    path = os.path.join(DATA, f"vocab_{name}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"name": name, "V": len(vocab), "vocab": vocab,
                   "scripts": scripts, "langs": langs}, fh, ensure_ascii=False)
    print(f"  wrote {path}  V={len(vocab)}")


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else "words"
    if what == "words":
        V, S, L = build_word_vocab()
        save("v5words", V, S, L)
    else:
        size = int(sys.argv[2]) if len(sys.argv) > 2 else 32768
        tk = build_bpe_vocab(size)
        V = tk.vocab
        save(f"lexbpe{size}", V, [script_of(w) for w in V], ["?"] * len(V))
