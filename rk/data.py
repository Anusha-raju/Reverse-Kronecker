"""Tokenised streams, with the eval firewall and the per-script accounting the
metrics need.

Two things are non-negotiable and both come from earlier sessions:

* Validation documents are held out at the *document* level and never enter a
  loss-bearing batch (Session 6 §13).
* Loss is reported in bits per byte, not per token. Session 4's fertility
  measurement means per-token loss is not comparable across scripts, and every
  arm here shares one tokenizer only by construction, not by right.
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from .corpus import Doc, script_of
from .tokenizer import BPETokenizer

CACHE = "data/cache"


def _key(tok: BPETokenizer, docs, tag) -> str:
    h = hashlib.sha256()
    h.update(tok.tokenizer_hash.encode())
    h.update(str(len(docs)).encode())
    h.update(tag.encode())
    return h.hexdigest()[:16]


def tokenize_docs(tok: BPETokenizer, docs: list[Doc], tag: str = "main"):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"stream_{_key(tok, docs, tag)}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return z["ids"], z["lane"], z["script"], list(z["lanes"]), list(z["scripts"])

    lanes, scripts = [], []
    lane_idx, script_idx = {}, {}
    ids_all, lane_all, script_all = [], [], []
    bos = tok.stoi["<bos>"]
    for d in docs:
        ids = tok.encode(d.text)
        if not ids:
            continue
        li = lane_idx.setdefault(d.lane, len(lanes))
        if li == len(lanes):
            lanes.append(d.lane)
        si = script_idx.setdefault(d.script, len(scripts))
        if si == len(scripts):
            scripts.append(d.script)
        ids_all.append(bos)
        lane_all.append(li)
        script_all.append(si)
        ids_all.extend(ids)
        lane_all.extend([li] * len(ids))
        script_all.extend([si] * len(ids))

    ids = np.asarray(ids_all, dtype=np.int32)
    lane = np.asarray(lane_all, dtype=np.int8)
    script = np.asarray(script_all, dtype=np.int8)
    np.savez_compressed(path, ids=ids, lane=lane, script=script,
                        lanes=np.array(lanes), scripts=np.array(scripts))
    return ids, lane, script, lanes, scripts


def token_byte_lengths(vocab: list[str]) -> np.ndarray:
    return np.array([max(len(t.encode("utf-8")), 1) for t in vocab], dtype=np.float32)


def split_docs(docs: list[Doc], val_frac: float = 0.06, seed: int = 3):
    """Document-level split. A document is entirely train or entirely val."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(docs))
    n_val = max(1, int(val_frac * len(docs)))
    val = {int(i) for i in order[:n_val]}
    tr = [d for i, d in enumerate(docs) if i not in val]
    va = [d for i, d in enumerate(docs) if i in val]
    return tr, va


class Batcher:
    def __init__(self, ids, script, seq_len, batch_size, seed=0, lane=None,
                 lane_names=None):
        self.ids = ids
        self.script = script
        self.lane = lane
        self.lane_names = lane_names
        self.T = seq_len
        self.B = batch_size
        self.rng = np.random.default_rng(seed)
        self.n = len(ids) - seq_len - 1
        self._pools = {}

    def pool(self, lanes: tuple[str, ...]) -> np.ndarray:
        """Start offsets whose whole window sits inside the named lanes.

        This is what makes the mixture-shift experiment a mixture shift rather
        than a change of random seed: the two phases draw from genuinely
        different parts of the corpus, chosen by lane, exactly as Session 5's
        stage boundaries do.
        """
        key = tuple(sorted(lanes))
        if key in self._pools:
            return self._pools[key]
        if self.lane is None:
            raise RuntimeError("Batcher built without lane labels")
        want = {self.lane_names.index(l) for l in lanes if l in self.lane_names}
        ok = np.isin(self.lane, list(want))
        # a window is admissible if its first and last position share the lane
        cand = np.flatnonzero(ok[: self.n])
        cand = cand[ok[np.minimum(cand + self.T, len(ok) - 1)]]
        self._pools[key] = cand
        return cand

    def batch_from(self, pool: np.ndarray):
        pos = pool[self.rng.integers(0, len(pool), size=self.B)]
        return self._gather(pos)

    def _gather(self, pos):
        x = np.stack([self.ids[p:p + self.T] for p in pos]).astype(np.int64)
        y = np.stack([self.ids[p + 1:p + 1 + self.T] for p in pos]).astype(np.int64)
        s = np.stack([self.script[p + 1:p + 1 + self.T] for p in pos]).astype(np.int64)
        return x, y, s

    def batch(self, lo: float = 0.0, hi: float = 1.0):
        """Sample start offsets from the fractional window [lo, hi) of the
        stream. The window is how the mixture-shift experiment moves the
        distribution mid-run without touching anything else."""
        a, b = int(lo * self.n), max(int(hi * self.n), int(lo * self.n) + 1)
        pos = self.rng.integers(a, b, size=self.B)
        return self._gather(pos)
