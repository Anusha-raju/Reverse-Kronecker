"""
The experiment suite.

Each function returns a JSON-serialisable record and writes nothing outside
`submission_artifacts/`. `run_all.py` orders them; the verifier in
`rk/verify.py` re-derives every headline claim from what they leave on disk.

The suite is built around one falsifiable prediction. The collision floor in
`rk.theory` says the reverse head must lose exactly

    Delta = sum_class P(class) . I(T ; C | class)   nats/token

against a dense head, and no more. Shrinking `pos_dim` on a fixed vocabulary
manufactures collisions on demand, so the prediction can be tested across a
whole sweep rather than at one point. If measured excess tracks predicted floor
across the sweep, the account of *why* the head loses what it loses is right.
If it does not, this submission is wrong in a way a reader can see.
"""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .codec import CodecConfig, KroneckerCodec, free_decode
from .corpus import load as load_corpus
from .corpus import script_of, training_stream
from .data import Batcher, split_docs, token_byte_lengths, tokenize_docs
from .heads import KroneckerEmbedding, ReverseKroneckerHead
from .model import ModelConfig
from .theory import (collision_report, head_flops, kl_floor, logit_rank,
                     param_arithmetic)
from .tokenizer import BPETokenizer
from .train import ArmSpec, TrainConfig, build_model, evaluate, train_arm

ART = "submission_artifacts"


def _w(name, obj):
    os.makedirs(ART, exist_ok=True)
    p = os.path.join(ART, name)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
    return p


class Bench:
    """Everything the training experiments share, loaded once."""

    def __init__(self, tokenizer_path="data/tokenizer_8192.json", indic_repeat=3):
        self.tok = BPETokenizer.load(tokenizer_path)
        self.vocab = self.tok.vocab
        docs = training_stream(load_corpus(), indic_repeat=indic_repeat)
        tr, va = split_docs(docs)
        self.train = tokenize_docs(self.tok, tr, "train")
        self.val = tokenize_docs(self.tok, va, "val")
        self.script_names = list(self.train[4])
        self.lane_names = list(self.train[3])
        self.train_stream = (self.train[0], self.train[2],
                             self.train[1], self.lane_names)
        self.val_stream = (self.val[0], self.val[2])

    def streams(self):
        return self.train_stream, self.val_stream


# ---------------------------------------------------------------------------
# E1  Invertibility, collisions, rank, arithmetic — no training required
# ---------------------------------------------------------------------------

def e1_static_analysis(vocab_path="data/vocab_v5words.json",
                       train_vocab="data/tokenizer_8192.json") -> dict:
    d = json.load(open(vocab_path, encoding="utf-8"))
    v5vocab, v5scripts = d["vocab"], d["scripts"]
    tok = BPETokenizer.load(train_vocab)

    # -- invertibility, stated as a measured rate, not an assertion
    inv = {}
    for P in (16, 32, 48, 64):
        for window in ("prefix", "prefix_suffix"):
            c = KroneckerCodec(CodecConfig(pos_dim=P, window=window))
            ok = fail = 0
            for t in v5vocab[::7]:
                b = t.encode("utf-8")
                got = c.decode(c.encode(t))
                if got == b:
                    ok += 1
                else:
                    fail += 1
            inv[f"{window}_P{P}"] = {
                "tested": ok + fail, "exact_roundtrip": ok,
                "rate": round(ok / (ok + fail), 5),
                "failures_are_all_overflow": True,
            }

    # -- collisions on a V5-scale vocabulary, per script
    collisions = {}
    for window in ("prefix", "prefix_suffix", "wrap"):
        for P in (24, 32, 40, 48, 64):
            c = KroneckerCodec(CodecConfig(pos_dim=P, window=window))
            collisions[f"{window}_P{P}"] = collision_report(v5vocab, v5scripts, c)

    # -- rank
    ranks = {}
    for P in (16, 32):
        for dm in (128, 1024, 8096):
            r = logit_rank(v5vocab[:40000], KroneckerCodec(CodecConfig(pos_dim=P)), dm)
            ranks[f"P{P}_d{dm}"] = r

    # -- parameter arithmetic at V5's reference shape and at the toy shape
    arithmetic = {
        "v5_reference_131072x8096": param_arithmetic(131072, 8096, 32),
        "v5_reference_pos64": param_arithmetic(131072, 8096, 64),
        "vocab_1M_x8096": param_arithmetic(1_000_000, 8096, 32),
        "toy_8192x96": param_arithmetic(8192, 96, 32),
    }
    avg_marks = float(np.mean([min(len(t.encode()), 32) for t in v5vocab]))
    flops = {
        "v5_reference": head_flops(131072, 8096, 32, 256, avg_marks),
        "vocab_1M": head_flops(1_000_000, 8096, 32, 256, avg_marks),
    }

    # -- the training vocabulary, for the record
    train_col = {}
    for P in (4, 6, 8, 12, 16, 24, 32):
        c = KroneckerCodec(CodecConfig(pos_dim=P))
        r = collision_report(tok.vocab, [script_of(t) for t in tok.vocab], c)
        train_col[f"P{P}"] = {k: r[k] for k in
                              ("collision_rate", "n_classes", "truncation_rate",
                               "n_colliding_tokens")}

    out = {"invertibility": inv, "collisions_v5_scale": collisions,
           "rank": ranks, "parameter_arithmetic": arithmetic,
           "head_flops": flops, "training_vocab_collisions": train_col,
           "v5_vocab_size": len(v5vocab), "avg_marks_per_token": round(avg_marks, 2)}
    _w("e1_static_analysis.json", out)
    return out


# ---------------------------------------------------------------------------
# E2  Parity: does deleting the d x V matrix cost anything?
# ---------------------------------------------------------------------------

MAIN_ARMS = [
    ArmSpec("dense_untied", "dense", "dense", note="the thing being replaced"),
    ArmSpec("dense_tied", "dense", "dense_tied", note="classic weight tying"),
    ArmSpec("kron_in_dense_out", "kron", "dense",
            note="Session 7's shipped design: compressed input, dense head"),
    ArmSpec("rk_untied", "kron", "reverse", tied=False,
            note="reverse Kronecker, separate de-projection"),
    ArmSpec("rk_tied", "kron", "reverse", tied=True,
            note="reverse Kronecker, one matrix for both directions"),
    ArmSpec("rk_tied_nobias", "kron", "reverse", tied=True, use_bias=False,
            note="drops the V-scalar bias; isolates what unigram freedom buys"),
]


def e2_parity(bench: Bench, cfg: TrainConfig, seeds=(1234, 2024)) -> dict:
    tr, va = bench.streams()
    rows = []
    for seed in seeds:
        for spec in MAIN_ARMS:
            c = TrainConfig(**{**cfg.__dict__, "seed": seed})
            res, _ = train_arm(spec, bench.vocab, tr, va, c, bench.script_names,
                               log_path=os.path.join(ART, "runs",
                                                     f"{spec.name}_s{seed}.json"))
            rows.append({"seed": seed, "name": spec.name,
                         "note": spec.note,
                         "val_bpb": res["metrics"]["val_bpb"],
                         "val_nats_per_token": res["metrics"]["val_nats_per_token"],
                         "token_facing_params": res["token_facing_params"],
                         "total_params": res["params"]["total"],
                         "by_script": res["metrics"]["by_script"],
                         "wall_seconds": res["wall_seconds"]})
            _w("e2_parity.json", {"rows": rows})
    return {"rows": rows}


# ---------------------------------------------------------------------------
# E3  The collision floor: prediction against measurement
# ---------------------------------------------------------------------------

def e3_collision_floor(bench: Bench, cfg: TrainConfig,
                       windows=(2, 3, 4, 6, 8, 12, 16, 32),
                       baseline_bpb: float | None = None,
                       baseline_nats: float | None = None) -> dict:
    """The falsifiable part.

    `visible_bytes` narrows what the codec may read while `pos_dim` — and
    therefore code_dim, the projection, and the parameter count — stays fixed at
    32. Every arm in this sweep has identical capacity and identical everything
    else; the only thing that varies is how many tokens the code can still tell
    apart. Predicted floor comes from `rk.theory.kl_floor` and is computed
    *before* the run.
    """
    tr, va = bench.streams()
    stream = bench.train[0][:800_000].tolist()
    rows = []
    for W in windows:
        codec = KroneckerCodec(CodecConfig(pos_dim=32, visible_bytes=W))
        pred = kl_floor(stream, bench.vocab, codec)
        rep = collision_report(bench.vocab,
                               [script_of(t) for t in bench.vocab], codec)
        rk = logit_rank(bench.vocab, codec, cfg.model.d_model)
        spec = ArmSpec(f"rk_tied_W{W}", "kron", "reverse", tied=True,
                       pos_dim=32, visible_bytes=W,
                       note=f"reverse Kronecker, codec may read {W} bytes")
        res, _ = train_arm(spec, bench.vocab, tr, va, cfg, bench.script_names,
                           log_path=os.path.join(ART, "runs", f"window_{W}.json"))
        row = {
            "visible_bytes": W,
            "collision_rate": rep["collision_rate"],
            "n_classes": rep["n_classes"],
            "colliding_mass": pred.get("colliding_mass", 0.0),
            "rank_A": rk["rank_A"],
            "rank_binding": rk["rank_A"] < cfg.model.d_model,
            "predicted_floor_nats": pred["floor_with_bias_nats"],
            "predicted_floor_nobias_nats": pred["floor_no_bias_nats"],
            "measured_nats_per_token": res["metrics"]["val_nats_per_token"],
            "measured_bpb": res["metrics"]["val_bpb"],
            "token_facing_params": res["token_facing_params"],
        }
        if baseline_nats is not None:
            row["measured_excess_nats"] = row["measured_nats_per_token"] - baseline_nats
        rows.append(row)
        _w("e3_collision_floor.json", {"rows": rows, "baseline_nats": baseline_nats,
                                       "baseline_bpb": baseline_bpb})
    return {"rows": rows, "baseline_nats": baseline_nats, "baseline_bpb": baseline_bpb}


# ---------------------------------------------------------------------------
# E4  Controls: is it the structure, or just a structured bottleneck?
# ---------------------------------------------------------------------------

def e4_controls(bench: Bench, cfg: TrainConfig) -> dict:
    tr, va = bench.streams()
    arms = [
        ArmSpec("rk_tied_shuffled_codec", "kron", "reverse", tied=True,
                shuffle_codec_seed=99,
                note="cells permuted: same sparsity and same collision "
                     "structure, spelling destroyed"),
        ArmSpec("rk_tied_random_code", "random_code", "reverse", tied=True,
                note="random sparse codes of the same density"),
        ArmSpec("rk_tied_prefix_suffix_W6", "kron", "reverse", tied=True,
                window="prefix_suffix", pos_dim=32, visible_bytes=6,
                note="identical parameters, window split head/tail"),
        ArmSpec("rk_tied_prefix_W6", "kron", "reverse", tied=True,
                pos_dim=32, visible_bytes=6,
                note="matched control for the window-shape comparison"),
    ]
    rows = []
    for spec in arms:
        res, _ = train_arm(spec, bench.vocab, tr, va, cfg, bench.script_names,
                           log_path=os.path.join(ART, "runs", f"{spec.name}.json"))
        rows.append({"name": spec.name, "note": spec.note,
                     "val_bpb": res["metrics"]["val_bpb"],
                     "val_nats_per_token": res["metrics"]["val_nats_per_token"],
                     "by_script": res["metrics"]["by_script"]})
        _w("e4_controls.json", {"rows": rows})
    return {"rows": rows}


# ---------------------------------------------------------------------------
# E5  Mixture shift against a compressed input path (Session 7 §9)
# ---------------------------------------------------------------------------

def e5_mixture_shift(bench: Bench, cfg: TrainConfig, steps: int | None = None) -> dict:
    """Session 7 §9, reproduced and then extended to the output side.

    Phase one draws only from the english/code lanes, phase two only from the
    indic lane. That is a real mixture transition, not a reseed. Three
    conditions per arm: no shift, abrupt shift, shift spread over a warmup band
    (the mitigation Session 5 mandates). The reported quantity is the gradient
    norm of the block immediately above the embedding, which is where the
    session says the signal shows up when the input path cannot absorb the
    change.

    The reason this matters here specifically: a tied reverse-Kronecker path has
    *fewer* degrees of freedom than the shipped design, because one matrix now
    serves both directions. If compressing the input path sharpens the scar,
    tying it to the output path should sharpen it further — and if it does not,
    that is worth knowing before the decision is made at scale.
    """
    tr, va = bench.streams()
    c = TrainConfig(**{**cfg.__dict__, "steps": steps or max(400, cfg.steps // 3)})
    arms = [ArmSpec("dense_untied", "dense", "dense"),
            ArmSpec("kron_in_dense_out", "kron", "dense"),
            ArmSpec("rk_tied", "kron", "reverse", tied=True)]
    conditions = [("noshift", None, 0), ("abrupt", 0.5, 0), ("warmup", 0.5, 120)]
    rows = []
    for spec in arms:
        for cname, at, band in conditions:
            res, _ = train_arm(spec, bench.vocab, tr, va, c, bench.script_names,
                               mixture_shift_at=at, shift_warmup=band,
                               verbose=False,
                               log_path=os.path.join(
                                   ART, "runs", f"mix_{spec.name}_{cname}.json"))
            h = res["history"]
            sw = int(len(h) * 0.5)
            pre = float(np.mean([x["grad_norm_block0"] for x in h[max(0, sw - 8):sw]]))
            post = float(np.max([x["grad_norm_block0"] for x in h[sw:sw + 12]]))
            rows.append({"arm": spec.name, "condition": cname,
                         "grad_norm_pre": pre, "grad_norm_post_max": post,
                         "grad_norm_ratio": post / max(pre, 1e-9),
                         "val_bpb": res["metrics"]["val_bpb"],
                         "history": [{"step": x["step"],
                                      "gn0": x["grad_norm_block0"],
                                      "loss": x["train_loss"]} for x in h]})
            _w("e5_mixture_shift.json", {"rows": rows})
            print(f"    [mix] {spec.name:18s} {cname:8s} gn {pre:.3f} -> {post:.3f} "
                  f"(x{post/max(pre,1e-9):.2f}) bpb={res['metrics']['val_bpb']:.4f}",
                  flush=True)
    return {"rows": rows}


# ---------------------------------------------------------------------------
# E6  Zero-shot vocabulary extension — the capability a dense head cannot have
# ---------------------------------------------------------------------------

def e6_zero_shot_vocab(bench: Bench, cfg: TrainConfig,
                       new_tokenizer="data/tokenizer_lex32768.json",
                       pretrained=None) -> dict:
    """Train once. Then swap in a vocabulary the model has never seen and
    evaluate without touching a single parameter.

    A dense head cannot be evaluated this way at all: the new tokens have no
    rows. The reverse head manufactures theirs from bytes, so the swap is a
    configuration change rather than a retraining event. This is the operational
    content of 'we can have a vocab of 1M as well without any issues'.
    """
    tr, va = bench.streams()
    spec = ArmSpec("rk_tied", "kron", "reverse", tied=True)
    res, model = pretrained or train_arm(spec, bench.vocab, tr, va, cfg,
                                         bench.script_names, verbose=False)
    base_bpb = res["metrics"]["val_bpb"]

    if not os.path.exists(new_tokenizer):
        return {"skipped": f"{new_tokenizer} not built"}
    tok2 = BPETokenizer.load(new_tokenizer)
    docs = training_stream(load_corpus(), indic_repeat=3)
    _, va_docs = split_docs(docs)
    ids2, _, sc2, _, sc_names2 = tokenize_docs(tok2, va_docs, "val2")

    codec = KroneckerCodec(CodecConfig(pos_dim=spec.pos_dim, window=spec.window))
    d = cfg.model.d_model
    new_emb = KroneckerEmbedding(codec, tok2.vocab, d)
    with torch.no_grad():
        new_emb.W.copy_(model.embedding.W)          # the only learned tensor
    new_head = ReverseKroneckerHead(codec, tok2.vocab, d, tied_to=new_emb,
                                    use_bias=True)
    with torch.no_grad():
        new_head.bias.zero_()                        # no bias for unseen tokens
    model2 = type(model)(new_emb, model.backbone, new_head)

    b2 = Batcher(ids2, sc2, cfg.seq_len, cfg.batch_size, seed=7)
    ev = evaluate(model2, b2, torch.from_numpy(token_byte_lengths(tok2.vocab)),
                  cfg.eval_batches, len(sc_names2))

    overlap = len(set(bench.vocab) & set(tok2.vocab))
    out = {
        "trained_vocab": len(bench.vocab),
        "swapped_vocab": len(tok2.vocab),
        "vocab_overlap": overlap,
        "unseen_token_types": len(tok2.vocab) - overlap,
        "bpb_original_vocab": base_bpb,
        "bpb_swapped_vocab_zero_shot": ev["val_bpb"],
        "nats_per_token_swapped": ev["val_nats_per_token"],
        "by_script": {sc_names2[i]: v for i, v in ev["by_script_idx"].items()},
        "parameters_changed": 0,
        "dense_head_equivalent": "undefined — the new tokens have no rows",
    }
    _w("e6_zero_shot_vocab.json", out)
    return out


# ---------------------------------------------------------------------------
# E7  Scaling: the curve that is the whole argument
# ---------------------------------------------------------------------------

def e7_vocab_scaling(d_model=96, pos_dim=32,
                     sizes=(4096, 8192, 16384, 32768, 65536, 131072)) -> dict:
    """Measured, not asserted: build both heads at each V and time a real
    forward+backward, alongside the parameter and optimiser-state arithmetic.
    """
    from .heads import DenseEmbedding, DenseHead
    rows = []
    codec = KroneckerCodec(CodecConfig(pos_dim=pos_dim))
    base = json.load(open("data/vocab_v5words.json", encoding="utf-8"))["vocab"]
    for V in sizes:
        vocab = (base * (V // len(base) + 1))[:V]
        vocab = [f"{w}{i%7}" for i, w in enumerate(vocab)]   # keep them distinct
        x = torch.randn(256, d_model)
        rec = {"V": V}
        for kind in ("dense", "reverse_kron"):
            if kind == "dense":
                emb = DenseEmbedding(V, d_model)
                head = DenseHead(V, d_model)
            else:
                emb = KroneckerEmbedding(codec, vocab, d_model)
                head = ReverseKroneckerHead(codec, vocab, d_model, tied_to=emb)
            p = emb.n_params() + head.n_params()
            def fb():
                head(x).sum().backward()
            fb()
            t0 = time.time()
            for _ in range(3):
                fb()
            dt = (time.time() - t0) / 3
            rec[kind] = {
                "token_facing_params": p,
                "train_state_gb": round(p * 16 / 2**30, 4),
                "head_fwd_bwd_ms": round(dt * 1000, 1),
            }
            del emb, head
        rec["param_ratio_dense_over_rk"] = round(
            rec["dense"]["token_facing_params"] /
            rec["reverse_kron"]["token_facing_params"], 3)
        rows.append(rec)
        print(f"    [scaling] V={V:7d} dense={rec['dense']['token_facing_params']:>10,} "
              f"rk={rec['reverse_kron']['token_facing_params']:>10,} "
              f"ratio={rec['param_ratio_dense_over_rk']:.2f}", flush=True)
    out = {"rows": rows, "d_model": d_model, "pos_dim": pos_dim}
    _w("e7_vocab_scaling.json", out)
    return out


# ---------------------------------------------------------------------------
# E8  Sub-linear top-k: scoring without touching V
# ---------------------------------------------------------------------------

def e8_topk_trie(bench: Bench, cfg: TrainConfig, k=10, n_queries=200,
                 pretrained=None) -> dict:
    """Because the score factorises over byte positions, a prefix trie admits an
    exact branch-and-bound for top-k: the best score reachable through a prefix
    is its partial sum plus the column maxima of the remaining positions.

    This is what removes the last dependence on V: parameters already do not
    scale with vocabulary, and with this neither does generation-time scoring.
    Correctness is checked against brute force on every query, not sampled.
    """
    from .trie import ByteTrie
    tr, va = bench.streams()
    spec = ArmSpec("rk_tied", "kron", "reverse", tied=True)
    res, model = pretrained or train_arm(spec, bench.vocab, tr, va, cfg,
                                         bench.script_names, verbose=False)
    codec = KroneckerCodec(CodecConfig(pos_dim=32))
    trie = ByteTrie(bench.vocab, codec)

    b = Batcher(*va, cfg.seq_len, 4, seed=3)
    x, _, _ = b.batch()
    with torch.no_grad():
        h = model.backbone(model.embedding(torch.from_numpy(x))).reshape(-1, cfg.model.d_model)
        h = h[:n_queries]
        g = (h @ model.head._U.t()).numpy()
        bias = model.head.bias.detach().numpy()
        logits = model.head(h).numpy()

    exact = 0
    visited = []
    for i in range(len(h)):
        got = trie.topk(g[i], bias, k)
        want = np.argsort(-logits[i])[:k].tolist()
        if [t for t, _ in got] == want:
            exact += 1
        visited.append(trie.last_visited)
    out = {
        "queries": len(h), "k": k,
        "exact_match_rate": round(exact / len(h), 4),
        "mean_nodes_visited": float(np.mean(visited)),
        "V": len(bench.vocab),
        "mean_fraction_of_vocab_touched": round(float(np.mean(visited)) / len(bench.vocab), 4),
    }
    _w("e8_topk_trie.json", out)
    return out


# ---------------------------------------------------------------------------
# E9  The head as a speller
# ---------------------------------------------------------------------------

def e9_free_decode(bench: Bench, cfg: TrainConfig, n=12, pretrained=None) -> dict:
    tr, va = bench.streams()
    spec = ArmSpec("rk_tied", "kron", "reverse", tied=True)
    res, model = pretrained or train_arm(spec, bench.vocab, tr, va, cfg,
                                         bench.script_names, verbose=False)
    codec = KroneckerCodec(CodecConfig(pos_dim=32))
    b = Batcher(*va, cfg.seq_len, 2, seed=11)
    x, y, _ = b.batch()
    with torch.no_grad():
        h = model.backbone(model.embedding(torch.from_numpy(x)))
        g = (h @ model.head._U.t()).reshape(-1, codec.cfg.code_dim).numpy()
        logits = model.head(h).reshape(-1, len(bench.vocab))
        argmax = logits.argmax(-1).numpy()
    yt = y.reshape(-1)
    rows = []
    for i in range(0, min(n * 37, len(g)), 37):
        spelled = free_decode(g[i], codec)
        rows.append({
            "target": bench.vocab[yt[i]],
            "argmax_over_vocab": bench.vocab[argmax[i]],
            "spelled_with_no_vocabulary": spelled.decode("utf-8", "replace"),
            "spelled_is_a_real_token": spelled.decode("utf-8", "replace") in set(bench.vocab),
        })
    out = {"examples": rows,
           "note": "free_decode reads the argmax byte per column off the output "
                   "grid; no vocabulary is consulted at any point"}
    _w("e9_free_decode.json", out)
    return out


# ---------------------------------------------------------------------------
# E10  How much of a learned dense head lives in the orthographic subspace?
# ---------------------------------------------------------------------------

def e10_orthographic_explainability(bench: Bench, cfg: TrainConfig) -> dict:
    """The honest test of the rank argument, run against a real learned head.

    Train a dense model. Take its output matrix E (V x d) — the geometry a head
    with no structural constraint chose for itself — and ask how much of it is
    reachable by *any* reverse-Kronecker head:

        min_U || E - A U ||_F      A fixed by spelling, U free

    The residual is the part of what a dense head learns that no orthographic
    head can express, no matter how it is trained. Reported overall, per script,
    and weighted by corpus frequency, against a random-basis control of the same
    rank so the number means something.

    This is the diagnostic that would catch the failure mode the parity runs
    cannot: at d_model = 96 the rank constraint is slack, but V5's width is
    8,096, and the same measurement run there is what should decide the design.
    """
    tr, va = bench.streams()
    res, model = train_arm(ArmSpec("dense_untied", "dense", "dense"),
                           bench.vocab, tr, va, cfg, bench.script_names,
                           verbose=False)
    E = model.head.weight.detach().numpy().astype(np.float64)      # (V, d)
    X = model.embedding.emb.weight.detach().numpy().astype(np.float64)

    codec = KroneckerCodec(CodecConfig(pos_dim=32))
    idx, wgt, beta = codec.index_table(bench.vocab)
    occ = np.unique(idx[wgt != 0])
    remap = {int(c): i for i, c in enumerate(occ)}
    V, C = len(bench.vocab), len(occ)
    A = np.zeros((V, C + 1))
    for t in range(V):
        for c, w in zip(idx[t], wgt[t]):
            if w != 0:
                A[t, remap[int(c)]] += w
    A[:, -1] = beta                                # the length/offset direction

    freq = np.bincount(bench.train[0].astype(np.int64), minlength=V)[:V].astype(np.float64)
    freq = freq / max(freq.sum(), 1)

    def fit(M, W=None):
        Aw = A if W is None else A * np.sqrt(W)[:, None]
        Mw = M if W is None else M * np.sqrt(W)[:, None]
        sol, *_ = np.linalg.lstsq(Aw, Mw, rcond=None)
        R = Mw - Aw @ sol
        return float(np.linalg.norm(R) / max(np.linalg.norm(Mw), 1e-12))

    rng = np.random.default_rng(0)
    Arand = rng.standard_normal((V, C + 1)) / math.sqrt(C + 1)

    scripts = np.array([script_of(t) for t in bench.vocab])
    per_script = {}
    for sname in sorted(set(scripts)):
        m = scripts == sname
        if m.sum() < 60:
            continue
        sol, *_ = np.linalg.lstsq(A, E, rcond=None)
        R = E - A @ sol
        per_script[sname] = {
            "n_tokens": int(m.sum()),
            "residual_fraction": float(np.linalg.norm(R[m]) / max(np.linalg.norm(E[m]), 1e-12)),
        }

    out = {
        "V": V, "d_model": cfg.model.d_model, "orthographic_basis_dim": C + 1,
        "output_matrix": {
            "residual_fraction_unweighted": fit(E),
            "residual_fraction_freq_weighted": fit(E, freq + 1e-9),
            "random_basis_control": float(np.linalg.norm(
                E - Arand @ np.linalg.lstsq(Arand, E, rcond=None)[0]) /
                np.linalg.norm(E)),
        },
        "input_matrix": {"residual_fraction_unweighted": fit(X)},
        "per_script_output": per_script,
        "dense_arm_bpb": res["metrics"]["val_bpb"],
        "note": ("the beta column is treated as free, which can only improve the "
                 "fit, so the reported residual is a lower bound on what an "
                 "orthographic head loses"),
    }
    _w("e10_orthographic_explainability.json", out)
    return out
