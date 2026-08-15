"""
A small decoder-only transformer. Deliberately unremarkable: every arm in the
study shares this stack byte-for-byte, so any difference in the results is
attributable to the input/output paths and to nothing else.

Position is rotary. Session 7 §11 rules the absolute learned table out for the
V5 long-context target and §12 hands the positional question to Session 8; RoPE
is the placeholder that does not confound this study with an untrained-row
artefact of its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    d_model: int = 128
    n_layer: int = 4
    n_head: int = 4
    d_ff_mult: int = 4
    seq_len: int = 128
    dropout: float = 0.0


def rope_cache(seq_len: int, head_dim: int, device, base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    f = torch.outer(t, inv)
    return torch.cos(f), torch.sin(f)


def apply_rope(x, cos, sin):
    # x: (B, H, T, Dh)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c = cos[: x.shape[-2]].unsqueeze(0).unsqueeze(0)
    s = sin[: x.shape[-2]].unsqueeze(0).unsqueeze(0)
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.dh = cfg.d_model // cfg.n_head
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        ff = cfg.d_ff_mult * cfg.d_model
        self.fc1 = nn.Linear(cfg.d_model, ff, bias=False)
        self.fc2 = nn.Linear(ff, cfg.d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(D, dim=2)
        q = q.view(B, T, self.n_head, self.dh).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.dh).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.dh).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        h = self.ln2(x)
        return x + self.fc2(F.gelu(self.fc1(h)))


class Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self._cache = None

    def forward(self, x):
        T = x.shape[1]
        if self._cache is None or self._cache[0].shape[0] < T:
            self._cache = rope_cache(max(T, self.cfg.seq_len),
                                     self.cfg.d_model // self.cfg.n_head, x.device)
        cos, sin = self._cache
        for b in self.blocks:
            x = b(x, cos[:T], sin[:T])
        return self.ln_f(x)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class LM(nn.Module):
    """Embedding + backbone + head, where embedding and head are swappable."""

    def __init__(self, embedding: nn.Module, backbone: Backbone, head: nn.Module):
        super().__init__()
        self.embedding = embedding
        self.backbone = backbone
        self.head = head

    def forward(self, ids):
        return self.head(self.backbone(self.embedding(ids)))

    def param_breakdown(self):
        return {
            "embedding": self.embedding.n_params(),
            "backbone": self.backbone.n_params(),
            "head": self.head.n_params(),
            "total": sum(p.numel() for p in self.parameters()),
        }
