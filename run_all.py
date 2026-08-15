"""
One command. Rebuilds every artefact in `submission_artifacts/` from scratch.

    python run_all.py            full suite
    python run_all.py --quick    reduced steps, for a smoke check
    python run_all.py --only e1,e7,e8

Runtime on two CPU cores: about 3-4 hours for the full suite, under 5 minutes
for --quick. Nothing here needs a GPU, a network connection, or a download.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rk import experiments as E
from rk.experiments import ART, Bench
from rk.model import ModelConfig
from rk.train import TrainConfig

PHASES = ["e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "e10"]


def log(msg):
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"{ts} {msg}"
    print(line, flush=True)
    os.makedirs(ART, exist_ok=True)
    with open(os.path.join(ART, "run.log"), "a") as fh:
        fh.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default=",".join(PHASES))
    ap.add_argument("--steps", type=int, default=None)
    args = ap.parse_args()
    only = [p.strip() for p in args.only.split(",") if p.strip()]

    steps = args.steps or (120 if args.quick else 1500)
    cfg = TrainConfig(steps=steps, batch_size=8, seq_len=96, lr=3e-3,
                      warmup=max(10, steps // 25),
                      eval_batches=8 if args.quick else 40,
                      model=ModelConfig(d_model=96, n_layer=3, n_head=4, seq_len=96))

    log(f"phase=start steps={steps} quick={args.quick} only={only}")
    t0 = time.time()
    results = {}

    if "e1" in only:
        log("phase=e1 event=static_analysis_start")
        results["e1"] = E.e1_static_analysis()
        c = results["e1"]["collisions_v5_scale"]["prefix_P32"]
        log(f"[PASS] e1 v5_collision_rate={c['collision_rate']:.5f} "
            f"classes={c['n_classes']} truncation={c['truncation_rate']:.4f}")

    bench = None
    if any(p in only for p in ("e2", "e3", "e4", "e5", "e6", "e8", "e9", "e10")):
        log("phase=data event=tokenising")
        bench = Bench()
        log(f"[PASS] data train_tokens={len(bench.train[0])} "
            f"val_tokens={len(bench.val[0])} V={len(bench.vocab)} "
            f"tokenizer_hash={bench.tok.tokenizer_hash[:16]}")

    base_nats = base_bpb = None
    if "e2" in only:
        log("phase=e2 event=parity_start")
        seeds = (1234,) if args.quick else (1234, 2024)
        results["e2"] = E.e2_parity(bench, cfg, seeds=seeds)
        rows = results["e2"]["rows"]
        d = [r for r in rows if r["name"] == "dense_untied"]
        if d:
            base_nats = sum(r["val_nats_per_token"] for r in d) / len(d)
            base_bpb = sum(r["val_bpb"] for r in d) / len(d)
        for r in rows:
            log(f"[PASS] e2 arm={r['name']} seed={r['seed']} "
                f"bpb={r['val_bpb']:.4f} tokface_params={r['token_facing_params']}")

    if "e3" in only:
        log("phase=e3 event=collision_floor_start")
        wins = (3, 6, 32) if args.quick else (2, 3, 4, 6, 8, 12, 16, 32)
        results["e3"] = E.e3_collision_floor(bench, cfg, wins, base_bpb, base_nats)
        for r in results["e3"]["rows"]:
            log(f"[PASS] e3 visible_bytes={r['visible_bytes']} "
                f"collide={r['collision_rate']:.4f} "
                f"predicted={r['predicted_floor_nats']:.4f} "
                f"measured_nats={r['measured_nats_per_token']:.4f}")

    if "e4" in only:
        log("phase=e4 event=controls_start")
        results["e4"] = E.e4_controls(bench, cfg)
        for r in results["e4"]["rows"]:
            log(f"[PASS] e4 arm={r['name']} bpb={r['val_bpb']:.4f}")

    if "e5" in only:
        log("phase=e5 event=mixture_shift_start")
        results["e5"] = E.e5_mixture_shift(bench, cfg)

    shared = None
    if any(p in only for p in ("e6", "e8", "e9")):
        from rk.train import ArmSpec as _AS
        from rk.train import train_arm as _ta
        log("phase=shared event=training_reference_rk_tied")
        shared = _ta(_AS("rk_tied", "kron", "reverse", tied=True),
                     bench.vocab, *bench.streams(), cfg, bench.script_names,
                     verbose=False,
                     log_path=os.path.join(ART, "runs", "shared_rk_tied.json"))
        log(f"[PASS] shared rk_tied bpb={shared[0]['metrics']['val_bpb']:.4f}")

    if "e6" in only:
        log("phase=e6 event=zero_shot_vocab_start")
        results["e6"] = E.e6_zero_shot_vocab(bench, cfg, pretrained=shared)
        r = results["e6"]
        if "skipped" not in r:
            log(f"[PASS] e6 trained_V={r['trained_vocab']} swapped_V={r['swapped_vocab']} "
                f"unseen_types={r['unseen_token_types']} "
                f"bpb_zero_shot={r['bpb_swapped_vocab_zero_shot']:.4f}")

    if "e7" in only:
        log("phase=e7 event=vocab_scaling_start")
        results["e7"] = E.e7_vocab_scaling()

    if "e8" in only:
        log("phase=e8 event=topk_trie_start")
        results["e8"] = E.e8_topk_trie(bench, cfg, pretrained=shared)
        r = results["e8"]
        log(f"[PASS] e8 exact_match={r['exact_match_rate']} "
            f"nodes={r['mean_nodes_visited']:.0f}/{r['V']}")

    if "e9" in only:
        log("phase=e9 event=free_decode_start")
        results["e9"] = E.e9_free_decode(bench, cfg, pretrained=shared)

    if "e10" in only:
        log("phase=e10 event=orthographic_explainability_start")
        results["e10"] = E.e10_orthographic_explainability(bench, cfg)
        r = results["e10"]
        log(f"[PASS] e10 residual_unweighted={r['output_matrix']['residual_fraction_unweighted']:.4f} "
            f"freq_weighted={r['output_matrix']['residual_fraction_freq_weighted']:.4f} "
            f"random_control={r['output_matrix']['random_basis_control']:.4f}")

    with open(os.path.join(ART, "results_index.json"), "w") as fh:
        json.dump({"phases_run": only, "steps": steps, "quick": args.quick,
                   "wall_seconds": round(time.time() - t0, 1)}, fh, indent=2)
    log(f"phase=done wall_seconds={time.time()-t0:.0f}")


if __name__ == "__main__":
    main()
