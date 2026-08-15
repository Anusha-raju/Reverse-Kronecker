"""
Input and output paths.

The claim this file implements
------------------------------
Session 7 §7 builds the input side: a token's row is manufactured from its
bytes by one shared projection, so the input path costs `code_dim x d` and does
not contain V at all. The output side was left as a dense `d x V` matrix, which
is where the remaining billion parameters live.

Reversing the codec closes that. Because the code is an affine image of a
sparse mark vector,

    kappa(t) = alpha_L . m(t) + beta_L . 1        (m(t) has one mark per byte)

the score of a token under a shared de-projection U is

    s(t | h) = <U^T h, kappa(t)> + b_t
             = alpha_L . sum_{p<L} g[byte_p(t), p]  +  beta_L . sum(g)  +  b_t
      where     g = U^T h                            (one 256 x pos_dim grid)

which is a *gather and sum over the token's own bytes*, exactly mirroring the
input path's gather. No `d x V` tensor is read, written, or stored. What is
stored instead is `U` (code_dim x d, independent of V) and an optional
per-token scalar bias (V, not V x d).

Equivalently, and this is the cleanest way to say it: the reverse head is a
dense output matrix whose rows are *manufactured from bytes on demand instead
of stored*. When tied, it is manufactured by the same matrix that manufactures
the input rows — so the reverse of Kronecker is weight tying carried out in
code space, which is what lets it keep the property ordinary tying loses: the
tied tensor is 8,192 x d, not V x d.

Two evaluation paths are provided and asserted equal in tests:
  materialise  build E = A U (V x d) once per forward, then h E^T.  Fast when V
               is small; also the literal demonstration of the sentence above.
  sparse       g = U^T h, then a sparse (V x code_dim) product.  The path that
               matters at V5 scale, where V >> code_dim.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .codec import KroneckerCodec


def matched_init_std(codec: KroneckerCodec, dense_std: float = 0.02) -> float:
    """Initialise the projection so its manufactured rows start at the same
    scale as a dense table's rows.

    The z-normalised code has unit variance across `code_dim` components, so
    ||kappa|| = sqrt(code_dim) and a projection drawn at the dense standard
    deviation would produce rows sqrt(8192) ~ 90x too large. Left uncorrected,
    every comparison in this repo would be measuring initialisation rather than
    architecture. This is a fairness control, not a tuning knob: it is derived,
    not searched.
    """
    if codec.cfg.znorm:
        return dense_std / math.sqrt(codec.cfg.code_dim)
    return dense_std


def _tables(codec: KroneckerCodec, vocab: Sequence[str]):
    idx, wgt, beta = codec.index_table(vocab)
    return (torch.from_numpy(idx).long(),
            torch.from_numpy(wgt).float(),
            torch.from_numpy(beta).float())


class KroneckerEmbedding(nn.Module):
    """Input path. One learned matrix, `code_dim x d_model`, no V anywhere."""

    def __init__(self, codec: KroneckerCodec, vocab: Sequence[str], d_model: int,
                 init_std: float | None = None, shuffle_codec_seed: int | None = None):
        super().__init__()
        self.codec = codec
        self.V = len(vocab)
        self.d_model = d_model
        self.code_dim = codec.cfg.code_dim
        init_std = matched_init_std(codec) if init_std is None else init_std
        idx, wgt, beta = _tables(codec, vocab)
        if shuffle_codec_seed is not None:
            # Negative control: keep the code's shape (same sparsity, same
            # length statistics, same collision structure) but destroy the
            # correspondence between cells and bytes, so orthographic
            # neighbours are no longer code neighbours.
            g = torch.Generator().manual_seed(shuffle_codec_seed)
            perm = torch.randperm(self.code_dim, generator=g)
            idx = perm[idx]
        self.register_buffer("idx", idx)
        self.register_buffer("wgt", wgt)
        self.register_buffer("beta", beta)
        self.W = nn.Parameter(torch.randn(self.code_dim, d_model) * init_std)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        shape = ids.shape
        flat = ids.reshape(-1)
        x = F.embedding_bag(self.idx[flat], self.W, mode="sum",
                            per_sample_weights=self.wgt[flat])
        x = x + self.beta[flat].unsqueeze(-1) * self.W.sum(0)
        return x.view(*shape, self.d_model)

    def n_params(self) -> int:
        return self.W.numel()


class DenseEmbedding(nn.Module):
    def __init__(self, V: int, d_model: int, init_std: float = 0.02):
        super().__init__()
        self.emb = nn.Embedding(V, d_model)
        nn.init.normal_(self.emb.weight, std=init_std)

    def forward(self, ids):
        return self.emb(ids)

    def n_params(self):
        return self.emb.weight.numel()


class DenseHead(nn.Module):
    """The `d x V` matrix this submission is trying to delete."""

    def __init__(self, V: int, d_model: int, tied_to: nn.Module | None = None):
        super().__init__()
        self.V, self.d_model = V, d_model
        self.tied = tied_to is not None
        if self.tied:
            self._src = [tied_to]
        else:
            self.weight = nn.Parameter(torch.randn(V, d_model) * 0.02)
        self.bias = nn.Parameter(torch.zeros(V))

    def forward(self, h):
        w = self._src[0].emb.weight if self.tied else self.weight
        return h @ w.t() + self.bias

    def n_params(self):
        return (0 if self.tied else self.weight.numel()) + self.bias.numel()


class ReverseKroneckerHead(nn.Module):
    """Output path with no `d x V` matrix.

    Parameters: U (code_dim x d), plus V scalars if `use_bias`.
    Buffers   : the same static byte index the input path uses.
    """

    def __init__(self, codec: KroneckerCodec, vocab: Sequence[str], d_model: int,
                 tied_to: KroneckerEmbedding | None = None,
                 use_bias: bool = True, mode: str = "materialise",
                 init_std: float | None = None, shuffle_codec_seed: int | None = None):
        super().__init__()
        init_std = matched_init_std(codec) if init_std is None else init_std
        self.codec = codec
        self.V = len(vocab)
        self.d_model = d_model
        self.code_dim = codec.cfg.code_dim
        self.mode = mode
        self.tied = tied_to is not None
        if self.tied:
            self._src = [tied_to]
            self.register_buffer("idx", tied_to.idx)
            self.register_buffer("wgt", tied_to.wgt)
            self.register_buffer("beta", tied_to.beta)
        else:
            idx, wgt, beta = _tables(codec, vocab)
            if shuffle_codec_seed is not None:
                g = torch.Generator().manual_seed(shuffle_codec_seed)
                perm = torch.randperm(self.code_dim, generator=g)
                idx = perm[idx]
            self.register_buffer("idx", idx)
            self.register_buffer("wgt", wgt)
            self.register_buffer("beta", beta)
            self.U = nn.Parameter(torch.randn(self.code_dim, d_model) * init_std)
        self.bias = nn.Parameter(torch.zeros(self.V)) if use_bias else None
        self._sparse_A = None

    # -- the manufactured output matrix ------------------------------------

    @property
    def _U(self) -> torch.Tensor:
        return self._src[0].W if self.tied else self.U

    def output_matrix(self) -> torch.Tensor:
        """E, the (V x d) output embedding, built from bytes rather than stored.

        Never checkpointed, never in the optimizer, discarded after use.
        """
        U = self._U
        E = F.embedding_bag(self.idx, U, mode="sum", per_sample_weights=self.wgt)
        return E + self.beta.unsqueeze(-1) * U.sum(0)

    def _sparse(self, device, dtype):
        if self._sparse_A is None or self._sparse_A.device != device:
            V, K = self.idx.shape
            rows = torch.arange(V, device=self.idx.device).unsqueeze(1).expand(V, K)
            mask = self.wgt != 0
            i = torch.stack([rows[mask], self.idx[mask]])
            A = torch.sparse_coo_tensor(i, self.wgt[mask], (V, self.code_dim))
            self._sparse_A = A.coalesce().to(device)
        return self._sparse_A

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.mode == "materialise":
            logits = h @ self.output_matrix().t()
        elif self.mode == "sparse":
            shape = h.shape[:-1]
            hf = h.reshape(-1, self.d_model)
            g = hf @ self._U.t()                    # (N, code_dim) — the grid
            A = self._sparse(h.device, h.dtype)
            logits = torch.sparse.mm(A, g.t()).t()  # gather-and-sum over bytes
            logits = logits + g.sum(-1, keepdim=True) * self.beta.unsqueeze(0)
            logits = logits.view(*shape, self.V)
        else:
            raise ValueError(self.mode)
        if self.bias is not None:
            logits = logits + self.bias
        return logits

    def grid(self, h: torch.Tensor) -> torch.Tensor:
        """The 256 x pos_dim output grid: what the model 'wants to spell'."""
        return (h @ self._U.t()).view(*h.shape[:-1], 256, self.codec.cfg.pos_dim)

    def n_params(self):
        n = 0 if self.tied else self.U.numel()
        return n + (self.bias.numel() if self.bias is not None else 0)


class RandomCodeEmbedding(KroneckerEmbedding):
    """Control arm: same sparsity, same length scaling, codes drawn at random.

    Isolates 'the input is a structured sparse code of this density' from 'the
    structure is the token's spelling'. If the reverse head's performance
    survives this substitution, the orthographic basis was doing nothing.
    """

    def __init__(self, codec, vocab, d_model, seed=0, **kw):
        super().__init__(codec, vocab, d_model, **kw)
        g = torch.Generator().manual_seed(seed)
        V, K = self.idx.shape
        newidx = torch.randint(0, self.code_dim, (V, K), generator=g)
        self.idx.copy_(newidx * (self.wgt != 0).long())
