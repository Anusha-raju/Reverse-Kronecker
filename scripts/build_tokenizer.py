import collections
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rk.corpus import load, script_of, training_stream
from rk.tokenizer import BPETokenizer

VOCAB = int(sys.argv[1]) if len(sys.argv) > 1 else 8192

docs = load()
stream = training_stream(docs, indic_repeat=3)
texts = [d.text for d in stream]
print(len(texts), "docs", sum(len(t) for t in texts) // 1000, "K chars")

t0 = time.time()
tk = BPETokenizer().train(texts, vocab_size=VOCAB)
print("train seconds", round(time.time() - t0, 1))
tk.save(f"data/tokenizer_{VOCAB}.json")
print("tokenizer_hash", tk.tokenizer_hash[:16])

c = collections.Counter(script_of(t) for t in tk.vocab)
print("vocab by script:", c.most_common())

for e in ["अंतर्राष्ट्रीयकरण", "अंतर्राष्ट्रीयता", "తెలుగు", " training", " trainer"]:
    ids = tk.encode(e)
    print(repr(e), ids, [tk.vocab[i] for i in ids])

# fertility per script, the Session 4 measurement
by_script = collections.defaultdict(lambda: [0, 0])
for d in docs[:4000]:
    n = len(tk.encode(d.text))
    by_script[d.script][0] += n
    by_script[d.script][1] += len(d.text)
print("chars/token by script:")
for k, (ntok, nch) in sorted(by_script.items(), key=lambda kv: -kv[1][1])[:12]:
    print(f"   {k:12s} {nch/max(ntok,1):5.2f}")
