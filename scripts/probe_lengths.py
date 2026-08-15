import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rk.corpus import BRAHMIC, load, script_of
from rk.tokenizer import pre_tokenize

docs = load()
words = collections.Counter()
for d in docs:
    for w in pre_tokenize(d.text):
        words[w.strip()] += 1
words.pop("", None)
print("distinct word forms:", len(words))

by = collections.defaultdict(list)
for w in words:
    by[script_of(w)].append(len(w.encode("utf-8")))

print(f"{'script':12s} {'n':>7s} {'mean':>6s} {'p50':>4s} {'p90':>4s} {'p99':>4s} {'max':>4s} {'>=32B':>7s}")
for s, lens in sorted(by.items(), key=lambda kv: -len(kv[1])):
    if len(lens) < 40:
        continue
    lens.sort()
    n = len(lens)
    p = lambda q: lens[min(n - 1, int(q * n))]
    over = sum(1 for x in lens if x >= 32) / n
    print(f"{s:12s} {n:7d} {sum(lens)/n:6.1f} {p(.5):4d} {p(.9):4d} {p(.99):4d} {lens[-1]:4d} {over:6.1%}")

brahmic_long = [w for w in words if script_of(w) in BRAHMIC and len(w.encode()) >= 32]
print("\nBrahmic word forms >= 32 bytes:", len(brahmic_long))
for w in sorted(brahmic_long, key=lambda x: -len(x.encode()))[:8]:
    print(f"   {len(w.encode()):3d}B  {w}")
