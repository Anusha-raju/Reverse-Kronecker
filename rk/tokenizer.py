"""
A small BPE tokenizer whose tokens are real text.

Two constraints come from the rest of this repo:

1. The Kronecker codec reads a token's UTF-8 bytes, so a token's stored form
   has to *be* the substring it matches. Byte-level BPE schemes that re-map
   bytes into a printable alias alphabet (the `Ġ` convention) would hand the
   codec fictional bytes and quietly change every collision count. So this
   tokenizer keeps the literal characters, spaces included.

2. The pre-tokenizer carries the two non-negotiable V5 switches named in the
   cohort's 40B tokenizer note: digits are split, and whitespace runs in code
   are preserved as their own tokens.

The tokenizer is frozen after training and identified by `tokenizer_hash`.
Session 7 §9 is emphatic about why: change the tokenizer and every token's
bytes change, so every code changes, and a projection trained against the old
codec is now facing one that no longer exists.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from typing import Iterable, Sequence

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]

# digits alone | whitespace runs | letter runs with optional leading space | anything else
_PRETOK = re.compile(
    r"""[0-9]|[ ]{2,}|\t+|\n+|[ ]?[^\s0-9\W_]+|[ ]?[^\s0-9\w]+|[ ]""",
    re.UNICODE,
)


def pre_tokenize(text: str) -> list[str]:
    return [m.group(0) for m in _PRETOK.finditer(text) if m.group(0)]


class BPETokenizer:
    def __init__(self):
        self.vocab: list[str] = []
        self.stoi: dict[str, int] = {}
        self.merges: list[tuple[str, str]] = []
        self.ranks: dict[tuple[str, str], int] = {}
        self._cache: dict[str, list[int]] = {}
        self.frozen = False

    # -- training ----------------------------------------------------------

    def train(self, texts: Iterable[str], vocab_size: int = 8192,
              min_freq: int = 2, verbose: bool = True) -> "BPETokenizer":
        word_freq: Counter[tuple[str, ...]] = Counter()
        for t in texts:
            for w in pre_tokenize(t):
                word_freq[tuple(w)] += 1

        alphabet = sorted({c for w in word_freq for c in w})
        self.vocab = list(SPECIALS) + alphabet
        target = max(0, vocab_size - len(self.vocab))

        words: list[list[str]] = [list(w) for w in word_freq]
        freqs: list[int] = [word_freq[w] for w in word_freq]

        pair_count: Counter[tuple[str, str]] = Counter()
        pair_where: dict[tuple[str, str], set[int]] = defaultdict(set)
        for i, w in enumerate(words):
            f = freqs[i]
            for a, b in zip(w, w[1:]):
                pair_count[(a, b)] += f
                pair_where[(a, b)].add(i)

        for step in range(target):
            if not pair_count:
                break
            pair, cnt = pair_count.most_common(1)[0]
            if cnt < min_freq:
                break
            merged = pair[0] + pair[1]
            self.merges.append(pair)
            self.vocab.append(merged)
            if verbose and (step + 1) % 1000 == 0:
                print(f"  [bpe] {step + 1}/{target} merges, last={merged!r} ({cnt})")

            for i in list(pair_where[pair]):
                w, f = words[i], freqs[i]
                for a, b in zip(w, w[1:]):
                    pair_count[(a, b)] -= f
                    if pair_count[(a, b)] <= 0:
                        del pair_count[(a, b)]
                        pair_where.pop((a, b), None)
                    else:
                        pair_where[(a, b)].discard(i)
                new: list[str] = []
                j = 0
                while j < len(w):
                    if j < len(w) - 1 and (w[j], w[j + 1]) == pair:
                        new.append(merged)
                        j += 2
                    else:
                        new.append(w[j])
                        j += 1
                words[i] = new
                for a, b in zip(new, new[1:]):
                    pair_count[(a, b)] += f
                    pair_where[(a, b)].add(i)
            pair_count.pop(pair, None)
            pair_where.pop(pair, None)

        self._finalize()
        if verbose:
            print(f"  [bpe] vocab={len(self.vocab)} merges={len(self.merges)}")
        return self

    def _finalize(self):
        self.stoi = {t: i for i, t in enumerate(self.vocab)}
        self.ranks = {p: i for i, p in enumerate(self.merges)}
        self._cache = {}
        self.frozen = True

    # -- inference ---------------------------------------------------------

    def _bpe_word(self, word: str) -> list[str]:
        syms = list(word)
        if len(syms) < 2:
            return syms
        while True:
            best, best_rank = None, None
            for pair in zip(syms, syms[1:]):
                r = self.ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = pair, r
            if best is None:
                break
            merged = best[0] + best[1]
            out, i = [], 0
            while i < len(syms):
                if i < len(syms) - 1 and (syms[i], syms[i + 1]) == best:
                    out.append(merged)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            syms = out
        return syms

    def encode(self, text: str) -> list[int]:
        unk = self.stoi["<unk>"]
        ids: list[int] = []
        for w in pre_tokenize(text):
            cached = self._cache.get(w)
            if cached is None:
                cached = [self.stoi.get(p, unk) for p in self._bpe_word(w)]
                if len(self._cache) < 400_000:
                    self._cache[w] = cached
            ids.extend(cached)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.vocab[i] for i in ids if i >= len(SPECIALS) or i > 3)

    def token_texts(self) -> list[str]:
        """Token surface strings. Specials get a stable, distinct byte form so
        they participate in the codec rather than being a silent hole."""
        return [t for t in self.vocab]

    # -- freezing ----------------------------------------------------------

    @property
    def tokenizer_hash(self) -> str:
        h = hashlib.sha256()
        h.update("\u0000".join(self.vocab).encode("utf-8"))
        h.update(b"||")
        h.update("".join(a + "" + b for a, b in self.merges).encode("utf-8"))
        h.update(b"||")
        h.update(_PRETOK.pattern.encode("utf-8"))
        return h.hexdigest()

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"vocab": self.vocab, "merges": self.merges,
                       "pretok": _PRETOK.pattern,
                       "tokenizer_hash": self.tokenizer_hash}, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        tk = cls()
        tk.vocab = d["vocab"]
        tk.merges = [tuple(m) for m in d["merges"]]
        tk._finalize()
        if tk.tokenizer_hash != d["tokenizer_hash"]:
            raise RuntimeError(
                "tokenizer_hash mismatch on load: the frozen contract is broken"
            )
        return tk
