import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rk.codec import CodecConfig, KroneckerCodec
from rk.theory import collision_report

d = json.load(open("data/vocab_v5words.json", encoding="utf-8"))
vocab, scripts = d["vocab"], d["scripts"]
print("V =", len(vocab))

for window in ("prefix", "prefix_suffix"):
    for P in (32, 48, 64):
        t0 = time.time()
        c = KroneckerCodec(CodecConfig(pos_dim=P, window=window))
        rep = collision_report(vocab, scripts, c)
        print(f"\n--- window={window} pos_dim={P}  ({time.time()-t0:.0f}s)")
        print(f"    overall collision rate {rep['collision_rate']:.4%}  "
              f"classes={rep['n_classes']}  truncated={rep['truncation_rate']:.2%}")
        for s, r in list(rep["per_script"].items())[:8]:
            if r["n_tokens"] < 200:
                continue
            print(f"    {s:12s} n={r['n_tokens']:6d} collide={r['collision_rate']:7.3%} "
                  f"classes={r['n_classes']:5d} max={r['max_class']:3d}")
