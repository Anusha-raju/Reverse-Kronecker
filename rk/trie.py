"""
Exact top-k over the reverse head without scoring the vocabulary.

The reverse head's score is a sum over the token's own byte cells,

    s(t) = sum_{p<L}  gw[byte_p, p]  +  beta_L . S  +  b_t

where `gw` is the output grid already scaled by alpha_L. Because the sum runs
over positions in order, a prefix of a token's bytes gives a *partial* score,
and the best score any completion of that prefix could reach is bounded by

    partial + sum_{q>p} max_byte gw[., q] + max over remaining tokens of (beta.S + b)

so a prefix trie over the vocabulary's bytes admits an exact branch-and-bound:
descend best-first, prune any node whose bound falls below the k-th best score
found so far. Nothing is approximated — the result is checked against brute
force on every query in E8.

This is the piece that finishes the argument. Removing the `d x V` matrix makes
the *parameters* independent of vocabulary; this makes the *decode-time work*
independent of it too, which is what "a vocab of 1M without any issues" has to
mean in practice.

The length-dependent terms (alpha_L, beta_L) vary with L, so the trie is built
per length class and the bound is taken over the classes still reachable. At
pos_dim 32 that is at most 32 classes and the bookkeeping is cheap.
"""

from __future__ import annotations

import heapq
from collections import defaultdict

import numpy as np

from .codec import KroneckerCodec


class ByteTrie:
    def __init__(self, vocab, codec: KroneckerCodec):
        self.codec = codec
        self.vocab = vocab
        self.P = codec.cfg.pos_dim
        self.last_visited = 0
        # children[node][byte] -> node ; terminal[node] -> list of token ids
        self.children: list[dict[int, int]] = [{}]
        self.terminal: dict[int, list[int]] = defaultdict(list)
        self.depth: list[int] = [0]
        for t, text in enumerate(vocab):
            b = text.encode("utf-8")[: self.P]
            node = 0
            for by in b:
                nxt = self.children[node].get(by)
                if nxt is None:
                    nxt = len(self.children)
                    self.children[node][by] = nxt
                    self.children.append({})
                    self.depth.append(self.depth[node] + 1)
                node = nxt
            self.terminal[node].append(t)
        self.n_nodes = len(self.children)

    def _grid(self, g: np.ndarray) -> np.ndarray:
        return np.asarray(g, dtype=np.float64).reshape(self.codec.cfg.char_dim, self.P)

    def topk(self, g: np.ndarray, bias: np.ndarray, k: int = 10):
        """Exact top-k (token_id, score). Sets `self.last_visited`."""
        grid = self._grid(g)
        S = float(grid.sum())
        P = self.P
        colmax = grid.max(axis=0)                      # (P,)
        suffix_max = np.zeros(P + 1)
        for p in range(P - 1, -1, -1):
            suffix_max[p] = suffix_max[p + 1] + max(colmax[p], 0.0)

        # per-length affine terms; the reachable-length bound at depth p is the
        # best (alpha, beta) combination over lengths >= p
        alphas = np.zeros(P + 1)
        betas = np.zeros(P + 1)
        for L in range(1, P + 1):
            a, b = self.codec.scale_terms(L)
            alphas[L], betas[L] = a, b
        bias_max = float(bias.max()) if bias is not None else 0.0

        def bound(depth: int, raw_partial: float) -> float:
            best = -np.inf
            for L in range(max(depth, 1), P + 1):
                v = alphas[L] * (raw_partial + suffix_max[depth]) + betas[L] * S
                if v > best:
                    best = v
            return best + bias_max

        heap = [(-bound(0, 0.0), 0, 0, 0.0)]
        found: list[tuple[float, int]] = []
        visited = 0
        while heap:
            negb, _, node, raw = heapq.heappop(heap)
            visited += 1
            if len(found) == k and -negb <= found[0][0]:
                break
            for t in self.terminal.get(node, ()):
                L = self.codec.byte_length(self.vocab[t])
                a, b = self.codec.scale_terms(L)
                sc = a * raw + b * S + (float(bias[t]) if bias is not None else 0.0)
                if len(found) < k:
                    heapq.heappush(found, (sc, t))
                elif sc > found[0][0]:
                    heapq.heapreplace(found, (sc, t))
            d = self.depth[node]
            if d >= P:
                continue
            for by, child in self.children[node].items():
                nraw = raw + grid[by, d]
                bnd = bound(d + 1, nraw)
                if len(found) == k and bnd <= found[0][0]:
                    continue
                heapq.heappush(heap, (-bnd, child, child, nraw))
        self.last_visited = visited
        return [(t, s) for s, t in sorted(found, key=lambda x: -x[0])]
