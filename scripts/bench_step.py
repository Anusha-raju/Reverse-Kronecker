import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F

from rk.corpus import load, training_stream
from rk.data import Batcher, split_docs, tokenize_docs
from rk.model import ModelConfig
from rk.tokenizer import BPETokenizer
from rk.train import ArmSpec, build_model

VOC = sys.argv[1] if len(sys.argv) > 1 else "data/tokenizer_4096.json"
tk = BPETokenizer.load(VOC)
docs = training_stream(load(), indic_repeat=3)
tr, va = split_docs(docs)
ids, lane, script, lanes, scripts = tokenize_docs(tk, tr, "train")
print("train tokens", len(ids), "scripts", len(scripts))

mcfg = ModelConfig(d_model=int(os.environ.get("D", 128)),
                   n_layer=int(os.environ.get("L", 4)),
                   n_head=4, seq_len=int(os.environ.get("T", 128)))
B = int(os.environ.get("B", 12))
b = Batcher(ids, script, mcfg.seq_len, B, seed=0)

for spec in [ArmSpec("dense", "dense", "dense"),
             ArmSpec("rk_tied", "kron", "reverse", tied=True),
             ArmSpec("rk_sparse", "kron", "reverse", tied=True, head_mode="sparse")]:
    m = build_model(spec, tk.vocab, mcfg)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x, y, s = b.batch()
    xt, yt = torch.from_numpy(x), torch.from_numpy(y).reshape(-1)
    for _ in range(2):
        loss = F.cross_entropy(m(xt).reshape(-1, len(tk.vocab)), yt)
        opt.zero_grad(); loss.backward(); opt.step()
    t0 = time.time()
    N = 6
    for _ in range(N):
        loss = F.cross_entropy(m(xt).reshape(-1, len(tk.vocab)), yt)
        opt.zero_grad(); loss.backward(); opt.step()
    dt = (time.time() - t0) / N
    pb = m.param_breakdown()
    print(f"{spec.name:12s} {dt*1000:7.0f} ms/step  params emb={pb['embedding']:>9,} "
          f"head={pb['head']:>9,} backbone={pb['backbone']:>9,} total={pb['total']:>10,}")
