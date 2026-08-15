"""
The training harness. Every arm shares the stack, the data order, the seed and
the step count; only the input and output paths change.

Metrics
-------
val_bpb            bits per byte over held-out documents (tokenizer-fair)
val_nats_per_token the same loss in the units the collision floor is expressed
                   in, so prediction and measurement can be compared directly
bpb_by_script      the number that decides whether a compressed path is being
                   paid for by one language on behalf of the others
grad_norm_block0   gradient norm of the layer immediately above the embedding,
                   which Session 7 §9 names as the leading indicator when the
                   input path cannot adapt
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .codec import CodecConfig, KroneckerCodec
from .data import Batcher, token_byte_lengths
from .heads import (DenseEmbedding, DenseHead, KroneckerEmbedding,
                    RandomCodeEmbedding, ReverseKroneckerHead)
from .model import LM, Backbone, ModelConfig

torch.set_num_threads(max(1, os.cpu_count() or 1))


@dataclass
class ArmSpec:
    name: str
    input_path: str = "kron"        # 'dense' | 'kron' | 'random_code'
    output_path: str = "reverse"    # 'dense' | 'dense_tied' | 'reverse'
    tied: bool = True
    use_bias: bool = True
    pos_dim: int = 32
    window: str = "prefix"
    visible_bytes: int | None = None
    shuffle_codec_seed: int | None = None
    head_mode: str = "materialise"
    note: str = ""


@dataclass
class TrainConfig:
    steps: int = 1200
    batch_size: int = 12
    seq_len: int = 128
    lr: float = 3e-3
    warmup: int = 60
    weight_decay: float = 0.01
    eval_every: int = 200
    eval_batches: int = 24
    seed: int = 1234
    model: ModelConfig = field(default_factory=ModelConfig)


def build_model(spec: ArmSpec, vocab: list[str], mcfg: ModelConfig) -> LM:
    codec = KroneckerCodec(CodecConfig(pos_dim=spec.pos_dim, window=spec.window,
                                       visible_bytes=spec.visible_bytes))
    V, d = len(vocab), mcfg.d_model

    if spec.input_path == "dense":
        emb = DenseEmbedding(V, d)
    elif spec.input_path == "random_code":
        emb = RandomCodeEmbedding(codec, vocab, d, seed=17)
    else:
        emb = KroneckerEmbedding(codec, vocab, d,
                                 shuffle_codec_seed=spec.shuffle_codec_seed)

    if spec.output_path == "dense":
        head = DenseHead(V, d)
    elif spec.output_path == "dense_tied":
        head = DenseHead(V, d, tied_to=emb)
    else:
        head = ReverseKroneckerHead(
            codec, vocab, d,
            tied_to=emb if spec.tied else None,
            use_bias=spec.use_bias, mode=spec.head_mode,
            shuffle_codec_seed=spec.shuffle_codec_seed)
    return LM(emb, Backbone(mcfg), head)


@torch.no_grad()
def evaluate(model, batcher: Batcher, byte_len: torch.Tensor, n_batches: int,
             n_scripts: int):
    model.eval()
    tot_nll, tot_tok, tot_bytes = 0.0, 0, 0.0
    per_nll = torch.zeros(n_scripts)
    per_bytes = torch.zeros(n_scripts)
    per_tok = torch.zeros(n_scripts)
    for _ in range(n_batches):
        x, y, s = batcher.batch()
        logits = model(torch.from_numpy(x))
        yt = torch.from_numpy(y).reshape(-1)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yt,
                              reduction="none")
        b = byte_len[yt]
        st = torch.from_numpy(s).reshape(-1)
        tot_nll += float(nll.sum())
        tot_tok += yt.numel()
        tot_bytes += float(b.sum())
        per_nll.index_add_(0, st, nll)
        per_bytes.index_add_(0, st, b)
        per_tok.index_add_(0, st, torch.ones_like(b))
    model.train()
    ln2 = math.log(2)
    by_script = {}
    for i in range(n_scripts):
        if per_tok[i] > 0:
            by_script[i] = {
                "bpb": float(per_nll[i] / ln2 / max(per_bytes[i], 1)),
                "nats_per_token": float(per_nll[i] / per_tok[i]),
                "tokens": int(per_tok[i]),
            }
    return {
        "val_nats_per_token": tot_nll / tot_tok,
        "val_bpb": tot_nll / ln2 / tot_bytes,
        "val_ppl": math.exp(tot_nll / tot_tok),
        "by_script_idx": by_script,
    }


def grad_norm_of(module) -> float:
    s = 0.0
    for p in module.parameters():
        if p.grad is not None:
            s += float(p.grad.detach().pow(2).sum())
    return math.sqrt(s)


def train_arm(spec: ArmSpec, vocab: list[str], train_stream, val_stream,
              cfg: TrainConfig, script_names: list[str],
              mixture_shift_at: float | None = None,
              shift_warmup: int = 0,
              phase_lanes=(("english", "code"), ("indic",)),
              log_path: str | None = None, verbose: bool = True) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = build_model(spec, vocab, cfg.model)
    byte_len = torch.from_numpy(token_byte_lengths(vocab))
    tr = Batcher(train_stream[0], train_stream[1], cfg.seq_len, cfg.batch_size,
                 seed=cfg.seed, lane=train_stream[2] if len(train_stream) > 2 else None,
                 lane_names=train_stream[3] if len(train_stream) > 3 else None)
    va = Batcher(val_stream[0], val_stream[1], cfg.seq_len, cfg.batch_size,
                 seed=cfg.seed + 1)
    poolA = poolB = None
    if mixture_shift_at is not None:
        poolA = tr.pool(phase_lanes[0])
        poolB = tr.pool(phase_lanes[1])

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": nodecay, "weight_decay": 0.0}], lr=cfg.lr, betas=(0.9, 0.95))

    def lr_at(i):
        if i < cfg.warmup:
            return cfg.lr * (i + 1) / cfg.warmup
        t = (i - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))

    hist, t0 = [], time.time()
    for step in range(cfg.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        if mixture_shift_at is None:
            x, y, s = tr.batch()
        else:
            k = mixture_shift_at * cfg.steps
            if step < k:
                frac = 0.0
            elif shift_warmup > 0:
                frac = min(1.0, (step - k) / shift_warmup)
            else:
                frac = 1.0
            nb = int(round(frac * cfg.batch_size))
            parts = []
            if nb < cfg.batch_size:
                parts.append(tr.batch_from(poolA)[:3])
            if nb > 0:
                parts.append(tr.batch_from(poolB)[:3])
            if len(parts) == 1:
                x, y, s = parts[0]
            else:
                a, b = parts
                x = np.concatenate([a[0][: cfg.batch_size - nb], b[0][:nb]])
                y = np.concatenate([a[1][: cfg.batch_size - nb], b[1][:nb]])
                s = np.concatenate([a[2][: cfg.batch_size - nb], b[2][:nb]])
        logits = model(torch.from_numpy(x))
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                               torch.from_numpy(y).reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn_block0 = grad_norm_of(model.backbone.blocks[0])
        gn_all = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 10 == 0 or step == cfg.steps - 1:
            hist.append({"step": step, "train_loss": float(loss),
                         "grad_norm_block0": gn_block0,
                         "grad_norm_total": float(gn_all), "lr": lr_at(step)})
        if verbose and step % 100 == 0:
            print(f"    [{spec.name}] step {step:5d} loss {float(loss):.4f} "
                  f"gn0 {gn_block0:.3f} ({time.time()-t0:.0f}s)", flush=True)

    ev = evaluate(model, va, byte_len, cfg.eval_batches, len(script_names))
    ev["by_script"] = {script_names[i]: v for i, v in ev.pop("by_script_idx").items()}
    pb = model.param_breakdown()
    result = {
        "arm": asdict(spec),
        "params": pb,
        "token_facing_params": pb["embedding"] + pb["head"],
        "metrics": ev,
        "history": hist,
        "wall_seconds": round(time.time() - t0, 1),
        "train_config": {k: (asdict(v) if hasattr(v, "__dataclass_fields__") else v)
                         for k, v in asdict(cfg).items()},
    }
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w") as fh:
            json.dump(result, fh, indent=2)
    if verbose:
        print(f"    [{spec.name}] done: bpb={ev['val_bpb']:.4f} "
              f"nats/tok={ev['val_nats_per_token']:.4f} "
              f"token-facing params={result['token_facing_params']:,} "
              f"({result['wall_seconds']}s)", flush=True)
    return result, model
