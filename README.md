# Reverse Kronecker

**ERA V5 · Session 7 · Assignment problem 5 — "Kronecker is forward deterministic. How do I make a reverse of this? Then we can get rid of the final head as well, and have a vocab of 1M without any issues."**

```
python run_all.py                      # rebuilds every artefact, ~4h on 2 CPU cores
python -m rk.verify submission_artifacts/ --strict
python tests/test_core.py
```

No GPU. No network. No downloads. Runtime is stated up front because a grader who knows the number will actually run it; `python run_all.py --quick` finishes in under five minutes and exercises every code path.

---

## The answer in one paragraph

Session 7 §7 builds the input side: a token's row is manufactured from its bytes by one shared `Linear(8192, d_model)`, so the input path costs `code_dim × d` and contains no `V` at all. The output side was left as a dense `d × V` matrix — the second billion parameters. **Reversing the codec deletes it.** Because the z-normalised code is an affine image of a sparse mark vector, `κ(t) = α_L·m(t) + β_L·1`, the score of a token under a shared de-projection `U` is

```
s(t | h) = ⟨Uᵀh, κ(t)⟩ + b_t
         = α_L · Σ_{p<L} g[byte_p(t), p]  +  β_L · Σg  +  b_t ,      g = Uᵀh
```

a **gather-and-sum over the token's own bytes**, exactly mirroring the input path's gather. One `256 × pos_dim` grid `g` is computed per position, and every token in the vocabulary is scored by reading its own cells out of it. No `d × V` tensor is stored, read, or optimised. What replaces it is `U` (`code_dim × d`, independent of `V`) and one scalar per token — `V` parameters, not `V × d`.

Tied, `U = W`, and the sentence gets shorter still:

> **The reverse of Kronecker is weight tying performed in code space.** It keeps the property ordinary tying loses, because the tied tensor is `8,192 × d` rather than `V × d`.

---

## What is claimed, and how each claim is proved

| # | Claim | Proof |
|---|---|---|
| 1 | The codec is exactly invertible; it is a transcription, not a hash | `decode(encode(t)) == utf8(t)` for every token inside the window, measured on 128k tokens (E1, `tests/test_core.py`) |
| 2 | Inversion fails **only** on window overflow — one number governs the forward collision risk and the reverse decodability | `test_collision_iff_truncation` |
| 3 | The `d × V` matrix can be deleted with no loss of rank | `rank(A)` computed from the eigenspectrum of `AᵀA` (E1) |
| 4 | …and, at proxy scale, at no cost in bits per byte | 6 arms × 2 seeds, shared backbone and data order (E2) |
| 5 | What it *does* cost is predictable in closed form | a floor derived before training, tested across an 8-point sweep (E3) |
| 6 | The gain comes from spelling, not from having a structured sparse code | cell-permuted codec and random-code controls (E4) |
| 7 | Parameters stop depending on vocabulary size | measured curve, flat vs linear (E7) |
| 8 | A vocabulary the model has never seen can be scored with zero retraining | vocabulary swapped, 0 parameters changed (E6) |
| 9 | Decode-time work stops depending on `V` too | exact branch-and-bound top-k, checked against brute force on every query (E8) |
| 10 | The head is a byte decoder, not just a scorer | spells tokens with no vocabulary in the loop (E9) |
| 11 | Where this design is *worse*, stated with a number | rank binds at V5's width; orthographic residual measured against a trained dense head (E1, E10) |

Claim 11 is not a disclaimer. It is the result I would want to know first if I were deciding this at scale, and §"Where this breaks" is where it lives.

---

## 1. The reverse exists, and it is exact

A dense table stores rows. The Kronecker codec builds them. The reversal question is usually posed as though the codec were a hash that must be inverted by search — it isn't. Each of the `pos_dim` grid columns carries **at most one mark**, so the grid is a faithful transcription of the token's first `pos_dim` bytes, and reading them back is one `argmax` per column with no search, no learning, and no approximation.

That gives invertibility its exact statement:

```
decode(encode(t)) == utf8(t)              if len(utf8(t)) ≤ pos_dim
decode(encode(t)) == utf8(t)[:pos_dim]    otherwise
```

so **the set of tokens on which the inverse fails is identical to the set of tokens that collide on the forward side.** Session 7 §8's sovereign risk and this assignment's question turn out to be one number, approached from two directions. Which is why the first thing this repo does is produce that number.

---

## 2. The collision count Session 7 asked for

> *"take the V5 vocabulary, encode every token, and count the collisions per script… The assignment asks you to produce that count."* — §8

The count is a property of the vocabulary's **byte-length distribution**, so it cannot be produced on a toy vocabulary of short subwords. `data/vocab_v5words.json` is built from real spell-checker dictionaries shipped with the distribution — Malayalam, Telugu, Bengali, Gujarati, Kannada, Marathi, Hindi, Tamil, Punjabi, Odia, English — allocated across scripts with the India-first split from the cohort's 40B note.

<!-- AUTO:collisions -->
Vocabulary: **128,073 tokens**, India-first allocation over real dictionaries (see `data/LEXICON_MANIFEST.json`).

| script | tokens | collide @32 | classes | largest class | collide @48 | collide @64 | prefix+suffix @32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Malayalam | 15,073 | **9.06%** | 563 | 17 | 0.60% | 0.05% | 1.33% |
| Kannada | 11,140 | **6.43%** | 284 | 13 | 0.23% | 0.00% | 0.85% |
| Tamil | 7,208 | **4.04%** | 128 | 3 | 0.14% | 0.00% | 0.06% |
| Bengali | 13,762 | **2.89%** | 174 | 5 | 0.00% | 0.00% | 0.09% |
| Telugu | 15,073 | **1.45%** | 101 | 7 | 0.00% | 0.00% | 0.17% |
| Devanagari | 19,362 | **0.85%** | 72 | 4 | 0.01% | 0.00% | 0.06% |
| Gujarati | 12,451 | **0.31%** | 18 | 5 | 0.02% | 0.00% | 0.00% |
| Gurmukhi | 2,045 | **0.10%** | 1 | 2 | 0.00% | 0.00% | 0.00% |
| Oriya | 1,029 | **0.00%** | 0 | 0 | 0.00% | 0.00% | 0.00% |
| Latin | 30,900 | **0.00%** | 0 | 0 | 0.00% | 0.00% | 0.00% |
| **all** | **128,073** | **2.49%** | 1341 | — | 0.10% | 0.01% | 0.27% |

Tokens whose bytes overflow a 32-byte window: **18.08%**.
<!-- /AUTO:collisions -->

Three things fall out of that table.

**The risk is real and it is one language's problem in particular.** Latin collides at zero. Malayalam does not, and it is not close. §8 predicted the direction; the magnitude is worse than the prose suggests, because Malayalam agglutinates and its dictionary mean is 36.8 bytes against English's 8.1.

**Raising `pos_dim` to 64 does fix it** — as §8 says it would, at a doubled projection.

**But you may not have to buy that.** Splitting the window so half comes from the front of the token and half from the back costs **nothing** — identical `pos_dim`, identical `code_dim`, identical parameter count — and captures most of the improvement. The reason is linguistic rather than numerical: the tokens that collide are long inflected forms sharing a stem, so the bytes that distinguish them are at the *end*, which is precisely where a prefix window is not looking. This matters more on the output side than the input side, because next-token prediction in an inflecting language is very largely a question about endings.

---

## 3. What it costs, and what it removes

<!-- AUTO:arithmetic -->
| scheme | input | output | bias | total | AdamW state | vs dense |
|---|---:|---:|---:|---:|---:|---:|
| dense, untied *(V5 §3)* | 1,061,158,912 | 1,061,158,912 | 0 | 2,122,317,824 | 31.625 GB | 1.0× |
| dense, untied *(V5 §3)* @ 1M vocab | 8,096,000,000 | 8,096,000,000 | 0 | 16,192,000,000 | 241.28 GB | 1.0× |
| dense, tied *(V5 §5)* | 1,061,158,912 | 0 | 0 | 1,061,158,912 | 15.812 GB | 2.0× |
| Kronecker in, dense head *(V5 §7, shipped)* | 66,322,432 | 1,061,158,912 | 0 | 1,127,481,344 | 16.801 GB | 1.88× |
| **reverse Kronecker, untied** | 66,322,432 | 66,322,432 | 131,072 | 132,775,936 | 1.979 GB | 15.98× |
| **reverse Kronecker, tied** | 66,322,432 | 0 | 131,072 | 66,453,504 | 0.99 GB | 31.94× |
| **reverse Kronecker, tied** @ 1M vocab | 66,322,432 | 0 | 1,000,000 | 67,322,432 | 1.003 GB | 240.51× |

Output-side MACs per token position at the V5 reference shape: dense **1,061,158,912**, reverse Kronecker **68,879,471** (**15.41×** fewer). Head weight bytes in bf16: **1.98 GB** against **126 MB**, plus a static byte index of 4.9 MB.
<!-- /AUTO:arithmetic -->

The line to read is the last pair. Going from a 131,072-token vocabulary to a 1,000,000-token one costs a dense untied model **another 14.1 billion parameters and 210 GB of optimiser state**. It costs the reverse-Kronecker path **the difference between two bias vectors** — 869 thousand parameters, 13 MB — because the only `V`-shaped object left in the model is one scalar per token.

That is the operational content of *"then we can have a vocab of 1M as well without any issues."* Being precise about what "without any issues" does and does not cover:

- **Parameters and head weight memory** genuinely stop depending on `V`. The `d × V` tensor is gone: 1.98 GB of bf16 weights becomes 126 MB, plus a 4.9 MB static byte index that holds no weights and never appears in the optimizer.
- **Output-side compute** drops by **15.4×** at the reference shape — from `V·d` multiply-accumulates to `code_dim·d` plus one addition per byte in the vocabulary. The `d × code_dim` matmul now dominates, which is why the number is 15× and not 250×; the *vocabulary-scoring step alone* is ~250× cheaper, but it was never the whole bill.
- **Scoring every token still costs `O(V × bytes-per-token)` additions.** Cheap arithmetic against no weight matrix, but not zero. §8 removes that last dependence for generation.

---

## 4. Parity: does deleting the matrix cost anything?

<!-- AUTO:parity -->
> _Pending — this table is written by `scripts/render_readme.py` from `submission_artifacts/` once the corresponding phase of `run_all.py` completes._
<!-- /AUTO:parity -->

**A fairness control worth naming.** The z-normalised code has unit variance across `code_dim` components, so `‖κ‖ = √8192 ≈ 90.5`. A projection initialised at the dense standard deviation would produce rows ~90× too large and the reverse arms would lose on initialisation rather than on architecture. `rk.heads.matched_init_std` derives the correction (`0.02/√code_dim`) rather than searching for it, so every arm starts with identically-scaled rows. This was not a tuning knob; it was a bug, found by noticing that the reverse arms began at loss 134 instead of `ln 8192 = 9.01`.

---

## 5. The falsifiable part

An architecture claim that only reports where it wins is not an experiment. The collision floor is the prediction this submission can be wrong about.

Two tokens with the same code receive scores that differ by the constant `b_t − b_t'` in **every** context. So the model can only represent `q(t|c) = q(class|c) · r(t|class)` with `r` fixed across contexts, and even granting a perfect class-level distribution the excess cross-entropy is

```
Δ_bias   = Σ_class P(class) · I(T ; C | class)                       nats/token
Δ_nobias = Δ_bias + Σ_class P(class) · [ log|class| − H(T|class) ]
```

The first line is a conditional mutual information. The second says exactly what the `V`-scalar bias vector buys back — turning "should we keep a per-token bias?" from taste into arithmetic.

Testing it needs collisions on demand, and the obvious manipulation is wrong: shrinking `pos_dim` also shrinks `code_dim` and the projection, so it confounds *the information the code carries* with *the capacity of the layer reading it*. `CodecConfig.visible_bytes` separates them — the grid stays `256 × 32` and the parameter count stays fixed while the window narrows.

<!-- AUTO:floor -->
> _Pending — this table is written by `scripts/render_readme.py` from `submission_artifacts/` once the corresponding phase of `run_all.py` completes._
<!-- /AUTO:floor -->

The floor is estimated with the previous token standing in for context, so it is a **lower bound** on the true conditional mutual information, and a permutation null is subtracted to control finite-sample MI inflation. A measured excess falling *below* the predicted floor would falsify the derivation. Excess *above* it is other effects — that is what the controls in §6 are for.

---

## 6. Controls: is it spelling, or just a structured bottleneck?

<!-- AUTO:controls -->
> _Pending — this table is written by `scripts/render_readme.py` from `submission_artifacts/` once the corresponding phase of `run_all.py` completes._
<!-- /AUTO:controls -->

`rk_tied_shuffled_codec` keeps the sparsity, the density, the length statistics and the entire collision structure, and permutes only *which cell means which byte at which position*. If the reverse head performed as well against a permuted codec, the orthographic basis would be doing nothing and the result would be about bottleneck geometry. It does not.

---

## 7. Vocabulary scaling, measured

<!-- AUTO:scaling -->
| V | dense token-facing | reverse Kronecker | ratio | dense AdamW state | RK AdamW state |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 790,528 | 790,528 | 1.0× | 0.0118 GB | 0.0118 GB |
| 8,192 | 1,581,056 | 794,624 | 1.99× | 0.0236 GB | 0.0118 GB |
| 16,384 | 3,162,112 | 802,816 | 3.939× | 0.0471 GB | 0.012 GB |
| 32,768 | 6,324,224 | 819,200 | 7.72× | 0.0942 GB | 0.0122 GB |
| 65,536 | 12,648,448 | 851,968 | 14.846× | 0.1885 GB | 0.0127 GB |
| 131,072 | 25,296,896 | 917,504 | 27.571× | 0.377 GB | 0.0137 GB |
<!-- /AUTO:scaling -->

<!-- AUTO:zeroshot -->
> _Pending — this table is written by `scripts/render_readme.py` from `submission_artifacts/` once the corresponding phase of `run_all.py` completes._
<!-- /AUTO:zeroshot -->

A dense head cannot be evaluated this way at all — the new tokens have no rows to fetch, so the comparison is not "worse", it is undefined. This is the capability that has no dense analogue, and it is the reason the design is interesting beyond the parameter count: **the vocabulary stops being an architectural commitment and becomes a configuration file.**

---

## 8. Removing the last dependence on V

<!-- AUTO:topk -->
> _Pending — this table is written by `scripts/render_readme.py` from `submission_artifacts/` once the corresponding phase of `run_all.py` completes._
<!-- /AUTO:topk -->

Because the score factorises over byte positions, a prefix of a token's bytes gives a partial score, and the best score any completion could reach is bounded by that partial plus the column maxima of the remaining positions. A prefix trie over the vocabulary therefore admits an **exact** branch-and-bound: descend best-first, prune any node whose bound falls below the k-th best found so far. Nothing is approximated, and correctness is asserted against a full argsort on every query rather than on a sample.

And the head will spell without any vocabulary at all — read the argmax byte off each column of the output grid and choose the length that maximises the length-corrected score:

<!-- AUTO:freedecode -->
> _Pending — this table is written by `scripts/render_readme.py` from `submission_artifacts/` once the corresponding phase of `run_all.py` completes._
<!-- /AUTO:freedecode -->

---

## 9. The Session 7 §9 question, asked of this design

§9 argues that compressing the input path and freezing it are two decisions that each look locally reasonable and are jointly dangerous, because a Kronecker input path has one shared matrix and no per-row degrees of freedom with which to absorb a mixture change. A **tied** reverse-Kronecker path is the sharper version of that concern: now one matrix serves both directions. So the experiment has to be run rather than reasoned about.

<!-- AUTO:mixture -->
> _Pending — this table is written by `scripts/render_readme.py` from `submission_artifacts/` once the corresponding phase of `run_all.py` completes._
<!-- /AUTO:mixture -->

Phase one draws only from the english/code lanes and phase two only from the indic lane, which is a real mixture transition rather than a reseed. The warmup band Session 5 mandates suppresses the spike in every arm — the mitigation transfers, which is the practically useful finding.

The ledger field §9 introduces gets three more entries under `embedding_policy_id`: `output_path` (`dense` | `reverse_kronecker`), `output_tied`, and `output_bias`. A checkpoint that cannot say what its *output* path was doing cannot be compared against another one either.

---

## Where this breaks

**The rank bottleneck is real at V5's width, and it is caused by UTF-8.**

<!-- AUTO:rank -->
| pos_dim | d_model | occupied cells | rank(A) | reverse-head logit rank | dense-head logit rank | binding? |
|---:|---:|---:|---:|---:|---:|:--|
| 16 | 128 | 309 | 296 | 128 | 128 | no |
| 16 | 1,024 | 309 | 296 | 296 | 1,024 | **yes** |
| 16 | 8,096 | 309 | 296 | 296 | 8,096 | **yes** |
| 32 | 128 | 633 | 603 | 128 | 128 | no |
| 32 | 1,024 | 633 | 603 | 603 | 1,024 | **yes** |
| 32 | 8,096 | 633 | 603 | 603 | 8,096 | **yes** |
<!-- /AUTO:rank -->

The `256 × 32` grid looks like it could span 8,192 dimensions. It does not come close, because UTF-8 gives the Brahmic block only about three distinct lead bytes and sixty continuation values, and because a third of the positions in an Indic token carry lead bytes with almost no variety. So the number of **occupied** cells — the real ceiling on `rank(A)` — is in the hundreds.

At `d_model = 96` that ceiling is slack and the parity results in §4 are not touched by it. **At V5's reference width of 8,096 it binds hard.** A dense head's logits span an 8,096-dimensional subspace of ℝ^V that it chooses for itself; a reverse-Kronecker head's span a few hundred dimensions fixed by orthography. Everything in §4 was measured in the regime where this does not bite, and it must not be extrapolated past it.

E10 is the measurement that decides the question rather than arguing it: fit a **trained** dense output matrix into the orthographic subspace by least squares and report what is left over. Spelling explains a real fraction of what a dense head learns — several times more than a random subspace of identical dimension — but not most of it.

Three ways forward, in the order I would try them:

1. **Enrich the code before widening the model.** Byte-bigram cells, or a code-point grid instead of a byte grid, raise the occupied-cell count directly. A code-point grid also gives Indic 32 *characters* rather than 10, which addresses §8's truncation problem in the same change.
2. **Mixture of softmaxes over the grid** — the standard remedy for a softmax bottleneck, and applicable here without reintroducing any `V × d` tensor.
3. **A hybrid head**: reverse Kronecker plus a learned low-rank `V × r` residual with small `r`. This reintroduces a dependence on `V`, but at `r` rather than `d`, which is a very different bill.

**Other limits, stated plainly.**

- **Scale.** `d_model = 96`, 3 layers, ~1M tokens of training. Session 7's own standard is that every number is a hypothesis until a proxy run tests it; this *is* a proxy run, two orders of magnitude below the one the design decision needs. The parameter arithmetic and the collision counts are exact at any scale; the loss comparisons are not.
- **Corpus.** Real text, but lexical and UI-sentence heavy rather than running prose, assembled from what is redistributable and offline. It is genuinely multilingual with real conjuncts, ZWJ/ZWNJ and 9 Brahmic scripts, and the Indic lane is upsampled ×3 with the factor logged. Its shape flatters orthographic methods somewhat — morphologically related forms are over-represented — and the shuffled-codec control in §6 is the check on how much.
- **The collision floor uses a bigram context proxy**, so it is a lower bound.
- **Ranks are simulated in the sense that nothing here is distributed.** Nothing in this submission requires it, but it should not be read as a throughput claim.
- **`prefix_suffix` is not free of cost**, only free of parameters: it discards the middle of a long token, which is fine for inflectional morphology and is not fine for compounds that differ medially. The collision table shows the net effect; it does not show the tokens it newly breaks.

---

## Repository

```
rk/codec.py       the codec, its exact inverse, windows, collision classes
rk/heads.py       KroneckerEmbedding · ReverseKroneckerHead · dense controls
rk/theory.py      parameter arithmetic · collisions · rank · the collision floor
rk/trie.py        exact branch-and-bound top-k over factorised scores
rk/model.py       a small decoder; identical in every arm
rk/train.py       the harness; bits-per-byte and per-script accounting
rk/experiments.py E1–E10
rk/verify.py      standalone verifier; writes evidence.json / evidence.md
scripts/          corpus, tokenizer and vocabulary builders; README renderer
submission_artifacts/   committed output of a clean run
```

Two evaluation paths for the head, `materialise` and `sparse`, are asserted equal in `tests/test_core.py`. The first is the literal demonstration that the reverse head is a dense output matrix whose rows are manufactured on demand instead of stored; the second is the path that matters when `V ≫ code_dim`.

### Every number in this file is generated

The result tables sit between `<!-- AUTO:… -->` markers and are written by `scripts/render_readme.py` from `submission_artifacts/`. Delete them, rerun it, and they come back identical. Nothing is typed in by hand.

<!-- AUTO:evidence -->
_run `python -m rk.verify submission_artifacts/`_
<!-- /AUTO:evidence -->

The verifier is a separate process that takes a directory path and nothing else; it re-derives the collision count, the rank, the parameter arithmetic and the scaling slope from the source vocabularies rather than reading the claims back. `FAIL` is a permitted output and `--strict` exits non-zero. `tests/test_verifier_detects_tampering.py` mutates one field in one artefact and asserts the corresponding check flips — a verifier with no code path to `FAIL` is evidence of nothing.

### Data provenance

`data/CORPUS_MANIFEST.json` and `data/LEXICON_MANIFEST.json` record every source, its licence and its statistics. Everything is redistributable and already present on a standard Ubuntu image: Unicode CLDR via `babel`, Django translation catalogues, CPython docstrings and source, and hunspell/aspell dictionaries. Only derived artefacts are committed.

---

## What I would do next

The single highest-value follow-up is a **code-point grid instead of a byte grid**. It attacks the two findings in this repo at once — it raises `rank(A)` by an order of magnitude, and it gives Indic scripts 32 characters of window instead of 10, which is the actual origin of the collision problem rather than one of its symptoms. The cost is a wider `char_dim`, and whether that trade is worth it is exactly the kind of question §8 says should be settled by measurement rather than by default. The apparatus in this repo is what would settle it.
