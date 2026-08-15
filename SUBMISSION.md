# Submission answers

## Which problem did you work on?

**Problem 5 — the reverse of Kronecker, and removing the output head.**

The Kronecker codec is not a hash. Each of the `pos_dim` grid columns carries at
most one mark, so the code is a lossless transcription of the token's first
`pos_dim` bytes and reading them back is exact — one `argmax` per column, no
search. The reverse therefore already exists; what has to be reversed is the
*projection*.

Because the z-normalised code is an affine image of a sparse mark vector, the
score of a token under a shared de-projection `U` is

    s(t | h) = <U'h, kappa(t)> + b_t
             = alpha_L * sum_p g[byte_p(t), p] + beta_L * sum(g) + b_t,  g = U'h

a gather-and-sum over the token's own bytes, mirroring the input path's gather.
No `d x V` matrix is stored, read or optimised. Tied, one matrix serves both
directions: **the reverse of Kronecker is weight tying performed in code space**,
which keeps the property ordinary tying loses because the tied tensor is
`8,192 x d` rather than `V x d`.

At V5's reference shape this removes 1.06B output parameters (~16 GB of AdamW
state). Going from a 131,072-token vocabulary to 1,000,000 costs a dense untied
model 8.1B parameters; it costs this design one extra bias vector, because the
only V-shaped object left in the model is one scalar per token.

**How it is proved.** Eleven claims, each with a named experiment: exact
invertibility measured on 128k tokens; rank of the code matrix computed from the
eigenspectrum; parity against dense/tied/shipped baselines over 6 arms x 2 seeds
with a derived (not tuned) initialisation scale; a **closed-form collision floor
derived before training and tested against measurement across an 8-point sweep**
that holds the parameter count fixed; shuffled-codec and random-code negative
controls; a measured vocabulary-scaling curve; a zero-shot vocabulary swap with
0 parameters changed; and an exact branch-and-bound top-k checked against brute
force on every query. A standalone verifier re-derives every headline number from
the source vocabularies in a fresh process, and a tamper test asserts it can FAIL.

I also produced the per-script collision count Session 7 sec.8 asks for, on a
128,073-token India-first vocabulary: 2.49% overall at `pos_dim=32`, **9.06% for
Malayalam**, 0% for Latin — and found that splitting the window head/tail gets
most of the way to `pos_dim=64` at zero parameter cost.

The README states where the design is worse, with numbers: at V5's width of
8,096, rank(A) binds hard, because UTF-8 gives the Brahmic block only ~3 lead
bytes and ~60 continuation values.

## GitHub README or App link

<REPO URL>

Caption: Reverse-Kronecker output head — README, code, generated artefacts and
an interactive results page (`webapp/index.html`).
