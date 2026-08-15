"""
The Kronecker byte codec, and its exact inverse.

Session 7, §7 defines the forward direction:

    kappa(t) = (1/sqrt(L)) * vec( sum_p  c[byte_p] (x) e[p] ),  then z-normalised
    L        = min(len(utf8(t)), pos_dim)

This module implements that, and then the thing the assignment asks for: the
*reverse*. The central observation is that the forward map is not a hash. Each
column of the 256 x pos_dim grid carries at most one mark, so the grid is a
faithful transcription of the first `pos_dim` bytes. Reading the bytes back off
the grid is exact. The only information the codec destroys is bytes past the
window — which is precisely the collision phenomenon of §8, and nothing else.

That gives the invertibility result its exact form:

    decode(encode(t)) == utf8(t)   for every token with len(utf8(t)) <= pos_dim
    decode(encode(t)) == utf8(t)[:pos_dim]  otherwise

so the set of tokens on which the inverse fails is *identical* to the set of
tokens that collide on the forward side. One number governs both directions.

Everything here is parameter-free. Nothing in this file learns.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np

CHAR_DIM = 256  # one row per possible byte value; fixed by UTF-8, not a choice


@dataclass(frozen=True)
class CodecConfig:
    pos_dim: int = 32
    char_dim: int = CHAR_DIM
    znorm: bool = True
    window: str = "prefix"  # 'prefix' | 'prefix_suffix' | 'wrap'
    visible_bytes: int | None = None
    """Bytes the codec is allowed to see, independent of the grid's width.

    Shrinking `pos_dim` manufactures collisions, but it also shrinks `code_dim`
    and therefore the projection, so a sweep over `pos_dim` confounds the
    information the code carries with the capacity of the layer reading it.
    `visible_bytes` separates them: the grid stays 256 x pos_dim and the
    parameter count stays fixed while the window narrows. Every collision
    experiment in this repo uses it for exactly that reason.
    """

    @property
    def effective_window(self) -> int:
        return min(self.visible_bytes or self.pos_dim, self.pos_dim)

    @property
    def code_dim(self) -> int:
        return self.char_dim * self.pos_dim

    def fingerprint(self) -> str:
        s = (f"{self.pos_dim}|{self.char_dim}|{int(self.znorm)}|{self.window}"
             f"|{self.effective_window}")
        return hashlib.sha256(s.encode()).hexdigest()[:16]


class KroneckerCodec:
    """Forward encoder + exact decoder for the byte-position Kronecker code.

    Windows
    -------
    prefix
        The shipped behaviour: `L = min(len(bytes), pos_dim)`, bytes past the
        window are dropped. Exactly reproduces the lab module.
    prefix_suffix
        Half the window from the front, half from the back. Same parameter
        count, same code dimension, but morphological suffixes survive — which
        matters far more on the output side than the input side, because
        next-token prediction in an inflecting language is largely a question
        about endings.
    wrap
        Position folded as `p mod pos_dim`, with marks accumulating. Never
        truncates, so no token is invisible; collisions become interference
        rather than erasure. Included as the length-unbounded control arm.
    """

    def __init__(self, cfg: CodecConfig | None = None, **kw):
        self.cfg = cfg or CodecConfig(**kw)

    # -- forward -----------------------------------------------------------

    def cells(self, text: str) -> tuple[list[int], list[float]]:
        """Return (flat cell indices, cell weights-before-scaling) for a token.

        A flat index is `byte_value * pos_dim + position`, i.e. the grid is
        stored row-major with byte value as the row, exactly as §7 draws it.
        """
        b = text.encode("utf-8")
        P = self.cfg.effective_window
        if self.cfg.window == "prefix":
            used = list(enumerate(b[:P]))
        elif self.cfg.window == "prefix_suffix":
            half = P // 2
            if len(b) <= P:
                used = list(enumerate(b))
            else:
                head = [(i, v) for i, v in enumerate(b[:half])]
                tail = [(half + i, v) for i, v in enumerate(b[-(P - half):])]
                used = head + tail
        elif self.cfg.window == "wrap":
            used = [(i % P, v) for i, v in enumerate(b)]
        else:
            raise ValueError(f"unknown window {self.cfg.window!r}")

        # The flat index always uses the full grid stride, so narrowing the
        # window never changes what a cell means.
        stride = self.cfg.pos_dim
        acc = defaultdict(float)
        for pos, val in used:
            acc[val * stride + pos] += 1.0
        idx = sorted(acc)
        return idx, [acc[i] for i in idx]

    def byte_length(self, text: str) -> int:
        """L, the normalisation length used by 1/sqrt(L)."""
        b = text.encode("utf-8")
        W = self.cfg.effective_window
        return min(len(b), W) if self.cfg.window != "wrap" else len(b)

    def scale_terms(self, L: int) -> tuple[float, float]:
        """(alpha, beta) such that  code = alpha * sparse_marks + beta * ones.

        With z-normalisation the code is dense, but it stays an *affine* image
        of the sparse mark vector, and both coefficients depend only on L. That
        is what keeps the reverse head exactly factorised (see rk.heads).
        """
        N = self.cfg.code_dim
        if L <= 0:
            return 0.0, 0.0
        if not self.cfg.znorm:
            return 1.0 / math.sqrt(L), 0.0
        mu = math.sqrt(L) / N
        var = 1.0 / N - L / (N * N)
        sigma = math.sqrt(max(var, 1e-12))
        return 1.0 / (math.sqrt(L) * sigma), -mu / sigma

    def encode(self, text: str) -> np.ndarray:
        """Dense code vector. Used for tests and for the analysis code; the
        model never materialises this (it uses embedding_bag / sparse mm)."""
        idx, w = self.cells(text)
        L = self.byte_length(text)
        alpha, beta = self.scale_terms(L)
        v = np.full(self.cfg.code_dim, beta, dtype=np.float64)
        for i, wi in zip(idx, w):
            v[i] += alpha * wi
        return v

    # -- reverse -----------------------------------------------------------

    def decode(self, code: np.ndarray, tol: float = 1e-6) -> bytes:
        """Exact inverse of `encode` for windows that do not fold.

        Recovers the marked cells by comparing against the code's own baseline
        (the beta term is the modal value of the vector), then reads one byte
        per occupied column. No search, no learning, no approximation.
        """
        P = self.cfg.pos_dim
        grid = np.asarray(code, dtype=np.float64).reshape(self.cfg.char_dim, P)
        P = self.cfg.effective_window
        baseline = np.median(grid)
        marked = grid - baseline > tol
        out = bytearray()
        for p in range(P):
            col = np.flatnonzero(marked[:, p])
            if col.size == 0:
                break  # first empty column ends the token
            out.append(int(col[np.argmax(grid[col, p])]))
        if self.cfg.window == "prefix_suffix":
            return bytes(out)  # positions are head||tail by construction
        return bytes(out)

    def roundtrip_ok(self, text: str) -> bool:
        b = text.encode("utf-8")
        want = b if len(b) <= self.cfg.effective_window else self._truncated(b)
        return self.decode(self.encode(text)) == want

    def _truncated(self, b: bytes) -> bytes:
        P = self.cfg.effective_window
        if self.cfg.window == "prefix":
            return b[:P]
        if self.cfg.window == "prefix_suffix":
            half = P // 2
            return b[:half] + b[-(P - half):]
        return b  # wrap: not byte-recoverable past P, handled by caller

    # -- vocabulary-level structures --------------------------------------

    def index_table(self, vocab: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build the static tables the model uses.

        Returns
        -------
        idx  : (V, K) int64, cell index per mark, padded with 0
        wgt  : (V, K) float32, alpha * multiplicity, zero on padding
        beta : (V,)  float32, the length-dependent constant term

        These are buffers, not parameters. Their size is V x K with K <= pos_dim,
        i.e. two bytes per (token, position) rather than d_model floats per
        token: 8.4 MB at V=131,072 against 2.12 GB for a dense table.
        """
        K = self.cfg.pos_dim
        V = len(vocab)
        idx = np.zeros((V, K), dtype=np.int64)
        wgt = np.zeros((V, K), dtype=np.float32)
        beta = np.zeros(V, dtype=np.float32)
        for t, text in enumerate(vocab):
            cells, mult = self.cells(text)
            L = self.byte_length(text)
            alpha, b = self.scale_terms(L)
            n = min(len(cells), K)
            if n:
                idx[t, :n] = cells[:n]
                wgt[t, :n] = [alpha * m for m in mult[:n]]
            beta[t] = b
        return idx, wgt, beta

    def code_key(self, text: str) -> tuple:
        """Hashable identity of a token's code. Two tokens share a key iff the
        codec maps them to the same vector — the collision relation of §8."""
        idx, w = self.cells(text)
        L = self.byte_length(text)
        return (L, tuple(idx), tuple(w))

    def collisions(self, vocab: Sequence[str]) -> dict[tuple, list[int]]:
        """Collision classes with more than one member."""
        groups: dict[tuple, list[int]] = defaultdict(list)
        for t, text in enumerate(vocab):
            groups[self.code_key(text)].append(t)
        return {k: v for k, v in groups.items() if len(v) > 1}


def free_decode(grid_logits: np.ndarray, codec: KroneckerCodec,
                max_len: int | None = None) -> bytes:
    """Vocabulary-free decode: read the most likely byte per position straight
    off the model's output grid, choosing the length that maximises the
    length-corrected score.

    This is the head running with no vocabulary at all. It is not how the
    reported model scores tokens (that uses exact renormalisation over V), but
    it is the demonstration that the output side has become a *byte* decoder:
    the model can spell a string that was never in any vocabulary.
    """
    P = codec.cfg.pos_dim
    g = np.asarray(grid_logits, dtype=np.float64).reshape(codec.cfg.char_dim, P)
    best_bytes = g.argmax(axis=0)
    best_vals = g.max(axis=0)
    S = g.sum()
    cum = np.cumsum(best_vals)
    upper = max_len or P
    best, best_score = 1, -np.inf
    for L in range(1, upper + 1):
        alpha, beta = codec.scale_terms(L)
        score = alpha * cum[L - 1] + beta * S
        if score > best_score:
            best_score, best = score, L
    return bytes(int(b) for b in best_bytes[:best])
