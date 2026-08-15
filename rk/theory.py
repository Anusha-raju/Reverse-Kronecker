"""
The analytic half of the submission.

Four results, all computable before a single step of training:

  1. `param_arithmetic`  — what the reverse head costs, and what it removes.
  2. `collision_report`  — the per-script collision count Session 7 §8 asks for,
                           now doubled in significance because a collision on
                           the output side is an *unfixable tie in the logits*.
  3. `logit_rank`        — the reverse head's logit space has the same rank
                           budget as a dense head. The difference is not
                           capacity, it is that the basis is given by spelling
                           instead of learned.
  4. `kl_floor`          — a closed form for the irreducible loss a colliding
                           vocabulary imposes, in nats per token, estimated
                           from corpus statistics. This is the falsifiable
                           prediction the training runs are checked against.

Result 4 is the one that makes this an experiment rather than an argument, so
its derivation is written out in full below.

------------------------------------------------------------------------------
The collision floor
------------------------------------------------------------------------------
Let tokens t, t' collide: kappa(t) = kappa(t'). Under the reverse head the
score of a token is

    s(t | h) = <h, U kappa(t)> + b_t

so colliding tokens receive scores that differ by the constant b_t - b_t' in
*every* context. The model can therefore represent

    q(t | c) = q(class(t) | c) . r(t | class(t))

where r is fixed across contexts. Even granting the model a perfect class-level
distribution, the excess cross-entropy is

    Delta = sum_class P(class) . min_r  E_c[ KL( p(. | class, c) || r ) ]

and the inner minimiser is the class-conditional marginal, giving

    Delta_bias   = sum_class P(class) . I(T ; C | class)                (nats)

With no per-token bias, r is forced uniform on the class, and

    Delta_nobias = sum_class P(class) . [ log|class| - H(T | class, C) ]
                 = Delta_bias + sum_class P(class) . [ log|class| - H(T|class) ]

The second term is exactly what the V-parameter bias vector buys back, which
turns "should we keep a per-token bias?" from taste into arithmetic.

Estimation. C is approximated by the single preceding token, so the reported
I(T;C|class) is a *lower* bound on the true conditional mutual information and
the reported floor is conservative. Finite-sample mutual information is biased
upward, so a permutation baseline (contexts shuffled within class) is computed
and subtracted; the corrected value is reported alongside the raw one.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .codec import CodecConfig, KroneckerCodec

BYTES_PER_PARAM_ADAMW = 16  # bf16 weight + bf16 grad + fp32 master + 2 fp32 moments


# ---------------------------------------------------------------------------
# 1. Parameter and memory arithmetic
# ---------------------------------------------------------------------------

@dataclass
class ParamBudget:
    scheme: str
    input_params: int
    output_params: int
    bias_params: int

    @property
    def total(self) -> int:
        return self.input_params + self.output_params + self.bias_params

    @property
    def train_gb(self) -> float:
        return self.total * BYTES_PER_PARAM_ADAMW / 2**30

    def as_dict(self):
        return {
            "scheme": self.scheme,
            "input_params": self.input_params,
            "output_params": self.output_params,
            "bias_params": self.bias_params,
            "total_params": self.total,
            "train_state_gb": round(self.train_gb, 3),
        }


def param_arithmetic(V: int, d: int, pos_dim: int = 32, char_dim: int = 256) -> dict:
    """Every scheme in the session, plus the two this submission adds."""
    code = char_dim * pos_dim
    schemes = {
        # Session 7 §3: the thing we are replacing.
        "dense_untied": ParamBudget("dense_untied", V * d, d * V, 0),
        "dense_tied": ParamBudget("dense_tied", V * d, 0, 0),
        # Session 7 §7: the shipped design — Kronecker in, dense head out.
        "kron_in_dense_out": ParamBudget("kron_in_dense_out", code * d, d * V, 0),
        # This submission.
        "reverse_kron_untied": ParamBudget("reverse_kron_untied", code * d, d * code, V),
        "reverse_kron_tied": ParamBudget("reverse_kron_tied", code * d, 0, V),
    }
    out = {k: v.as_dict() for k, v in schemes.items()}
    base = schemes["dense_untied"].total
    for k, v in schemes.items():
        out[k]["reduction_vs_dense_untied"] = round(1 - v.total / base, 6)
        out[k]["x_smaller"] = round(base / v.total, 2)
    out["_config"] = {"V": V, "d_model": d, "pos_dim": pos_dim,
                      "char_dim": char_dim, "code_dim": code}
    return out


def head_flops(V: int, d: int, pos_dim: int, char_dim: int, avg_marks: float) -> dict:
    """Multiply-accumulates per token position, output side only.

    The reverse head trades a dense (d x V) matmul for a (d x code_dim) matmul
    plus a sparse (code_dim x V) product whose non-zero count is the *number of
    bytes in the vocabulary*, not V x d. Reported honestly: the parameter cost
    stops depending on V; the score-all-tokens compute does not, it merely gets
    ~d/avg_marks times cheaper and stops touching a V x d weight tensor.
    """
    code = char_dim * pos_dim
    dense = d * V
    rk = d * code + V * avg_marks
    return {
        "dense_head_macs_per_pos": dense,
        "reverse_kron_macs_per_pos": int(rk),
        "speedup": round(dense / rk, 2),
        "dense_head_weight_bytes_bf16": 2 * d * V,
        "reverse_head_weight_bytes_bf16": 2 * d * code,
        "static_index_bytes": int(V * avg_marks * 2),
    }


# ---------------------------------------------------------------------------
# 2. Collisions
# ---------------------------------------------------------------------------

def collision_report(vocab: Sequence[str], scripts: Sequence[str],
                     codec: KroneckerCodec) -> dict:
    classes = codec.collisions(vocab)
    colliding = {t for members in classes.values() for t in members}

    per_script: dict[str, dict] = {}
    tot_by_script = Counter(scripts)
    for s in tot_by_script:
        per_script[s] = {"n_tokens": tot_by_script[s], "n_colliding": 0,
                         "n_classes": 0, "max_class": 0, "examples": []}
    for members in classes.values():
        s = scripts[members[0]]
        rec = per_script.setdefault(
            s, {"n_tokens": tot_by_script.get(s, 0), "n_colliding": 0,
                "n_classes": 0, "max_class": 0, "examples": []})
        rec["n_classes"] += 1
        rec["max_class"] = max(rec["max_class"], len(members))
        for t in members:
            per_script[scripts[t]]["n_colliding"] += 1
        if len(rec["examples"]) < 4:
            rec["examples"].append([vocab[t] for t in members[:3]])
    for s, rec in per_script.items():
        rec["collision_rate"] = round(rec["n_colliding"] / max(rec["n_tokens"], 1), 5)

    truncated = sum(1 for w in vocab
                    if len(w.encode("utf-8")) > codec.cfg.pos_dim)
    return {
        "pos_dim": codec.cfg.pos_dim,
        "window": codec.cfg.window,
        "V": len(vocab),
        "n_distinct_codes": len(vocab) - (len(colliding) - len(classes)),
        "n_colliding_tokens": len(colliding),
        "n_classes": len(classes),
        "collision_rate": round(len(colliding) / max(len(vocab), 1), 5),
        "n_truncated_tokens": truncated,
        "truncation_rate": round(truncated / max(len(vocab), 1), 5),
        "per_script": dict(sorted(per_script.items(),
                                  key=lambda kv: -kv[1]["collision_rate"])),
    }


# ---------------------------------------------------------------------------
# 3. Rank of the achievable logit space
# ---------------------------------------------------------------------------

def logit_rank(vocab: Sequence[str], codec: KroneckerCodec, d_model: int,
               tol: float = 1e-8, max_cells: int = 8192) -> dict:
    """rank of A, the fixed V x code_dim code matrix.

    Achievable logit vectors of the reverse head are  A (U^T h) + beta_terms,
    so they lie in a subspace of dimension  min(d_model, rank(A)).  A dense
    head's logits lie in a subspace of dimension  min(d_model, V).  When
    rank(A) >= d_model the two heads have the *same* rank budget and the only
    difference is that A is fixed by orthography while the dense head learns
    its basis. That is the claim this function checks numerically.
    """
    idx, wgt, beta = codec.index_table(vocab)
    occupied = np.unique(idx[wgt != 0])
    if occupied.size == 0:
        return {"rank_A": 0, "occupied_cells": 0}
    remap = {int(c): i for i, c in enumerate(occupied)}
    C = len(occupied)
    if C > max_cells:
        occupied = occupied[:max_cells]
        remap = {int(c): i for i, c in enumerate(occupied)}
        C = len(occupied)

    gram = np.zeros((C, C), dtype=np.float64)
    for r in range(len(vocab)):
        cols = [remap[int(c)] for c, w in zip(idx[r], wgt[r])
                if w != 0 and int(c) in remap]
        if not cols:
            continue
        v = np.zeros(C)
        for c, w in zip(cols, [w for w in wgt[r] if w != 0]):
            v[c] += w
        gram += np.outer(v, v)

    ev = np.linalg.eigvalsh(gram)
    thresh = max(ev[-1], 1.0) * tol
    rank = int((ev > thresh).sum())
    return {
        "V": len(vocab),
        "code_dim": codec.cfg.code_dim,
        "occupied_cells": int(C),
        "rank_A": rank,
        "d_model": d_model,
        "reverse_head_logit_rank": int(min(d_model, rank)),
        "dense_head_logit_rank": int(min(d_model, len(vocab))),
        "rank_parity": bool(min(d_model, rank) == min(d_model, len(vocab))),
    }


# ---------------------------------------------------------------------------
# 4. The collision floor
# ---------------------------------------------------------------------------

def _mi_and_entropy(pairs: list[tuple[int, int]]) -> tuple[float, float, int]:
    """I(T;Prev) and H(T) in nats for one collision class, plus support size."""
    n = len(pairs)
    if n == 0:
        return 0.0, 0.0, 0
    joint = Counter(pairs)
    pt = Counter(t for _, t in pairs)
    pc = Counter(c for c, _ in pairs)
    mi = 0.0
    for (c, t), k in joint.items():
        pxy = k / n
        mi += pxy * math.log(pxy / ((pc[c] / n) * (pt[t] / n)))
    ht = -sum((k / n) * math.log(k / n) for k in pt.values())
    return mi, ht, len(pt)


def kl_floor(token_stream: Sequence[int], vocab: Sequence[str],
             codec: KroneckerCodec, n_permutations: int = 3,
             seed: int = 0) -> dict:
    """Predicted irreducible excess NLL, in nats per token.

    `token_stream` is the corpus as token ids; context is approximated by the
    immediately preceding token.
    """
    rng = np.random.default_rng(seed)
    classes = codec.collisions(vocab)
    if not classes:
        return {"n_classes": 0, "floor_with_bias_nats": 0.0,
                "floor_no_bias_nats": 0.0, "bias_value_nats": 0.0,
                "note": "no collisions at this (pos_dim, window, vocabulary)"}

    class_of: dict[int, int] = {}
    for ci, members in enumerate(classes.values()):
        for t in members:
            class_of[t] = ci
    sizes = [len(m) for m in classes.values()]

    per_class: dict[int, list[tuple[int, int]]] = defaultdict(list)
    N = 0
    for i in range(1, len(token_stream)):
        t = token_stream[i]
        N += 1
        ci = class_of.get(t)
        if ci is not None:
            per_class[ci].append((token_stream[i - 1], t))
    if N == 0:
        return {"n_classes": len(classes), "floor_with_bias_nats": 0.0,
                "floor_no_bias_nats": 0.0, "bias_value_nats": 0.0}

    floor_bias = floor_nobias = mi_raw = mi_null = 0.0
    covered = 0
    for ci, pairs in per_class.items():
        w = len(pairs) / N
        covered += len(pairs)
        mi, ht, _ = _mi_and_entropy(pairs)
        # permutation control for finite-sample MI inflation
        null = 0.0
        if n_permutations and len(pairs) > 4:
            ctx = np.array([c for c, _ in pairs])
            toks = [t for _, t in pairs]
            for _ in range(n_permutations):
                sh = rng.permutation(ctx)
                m, _, _ = _mi_and_entropy(list(zip(sh.tolist(), toks)))
                null += m
            null /= n_permutations
        mi_raw += w * mi
        mi_null += w * null
        mi_c = max(mi - null, 0.0)
        floor_bias += w * mi_c
        floor_nobias += w * (mi_c + math.log(sizes[ci]) - ht)

    return {
        "n_classes": len(classes),
        "n_colliding_types": sum(sizes),
        "max_class_size": max(sizes),
        "corpus_tokens": N,
        "colliding_token_occurrences": covered,
        "colliding_mass": round(covered / N, 6),
        "floor_with_bias_nats": round(floor_bias, 6),
        "floor_no_bias_nats": round(floor_nobias, 6),
        "bias_value_nats": round(floor_nobias - floor_bias, 6),
        "floor_with_bias_bits": round(floor_bias / math.log(2), 6),
        "floor_no_bias_bits": round(floor_nobias / math.log(2), 6),
        "mi_raw_nats": round(mi_raw, 6),
        "mi_permutation_null_nats": round(mi_null, 6),
        "note": ("context approximated by the previous token, so this is a "
                 "lower bound on the true floor; permutation null subtracted"),
    }


def sweep_pos_dim(vocab: Sequence[str], scripts: Sequence[str],
                  token_stream: Sequence[int], pos_dims: Sequence[int],
                  window: str = "prefix", d_model: int = 128) -> list[dict]:
    rows = []
    for P in pos_dims:
        codec = KroneckerCodec(CodecConfig(pos_dim=P, window=window))
        rep = collision_report(vocab, scripts, codec)
        floor = kl_floor(token_stream, vocab, codec)
        rows.append({"pos_dim": P, "window": window,
                     "collision_rate": rep["collision_rate"],
                     "n_classes": rep["n_classes"],
                     "truncation_rate": rep["truncation_rate"],
                     "floor_with_bias_nats": floor["floor_with_bias_nats"],
                     "floor_no_bias_nats": floor["floor_no_bias_nats"],
                     "colliding_mass": floor.get("colliding_mass", 0.0)})
    return rows
