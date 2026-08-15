"""Invariants. These are the checks that make the claims falsifiable."""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rk.codec import CodecConfig, KroneckerCodec, free_decode
from rk.heads import KroneckerEmbedding, ReverseKroneckerHead
from rk.theory import logit_rank

VOCAB = ["the", " training", " trainer", "भारत", "अंतर्राष्ट्रीयकरण",
         "అంతర్జాతీయం", "കേരളത്തിലെ", "a", "  ", "9", "<pad>"]


def test_roundtrip_exact():
    """decode(encode(t)) == utf8(t) for every token inside the window."""
    for P in (16, 32, 64):
        c = KroneckerCodec(CodecConfig(pos_dim=P))
        for t in VOCAB:
            b = t.encode("utf-8")
            got = c.decode(c.encode(t))
            assert got == b[:P], (P, t, got, b[:P])
    print("  ok  exact round-trip, prefix window")


def test_roundtrip_prefix_suffix():
    c = KroneckerCodec(CodecConfig(pos_dim=32, window="prefix_suffix"))
    for t in VOCAB:
        b = t.encode("utf-8")
        want = b if len(b) <= 32 else b[:16] + b[-16:]
        assert c.decode(c.encode(t)) == want, t
    print("  ok  exact round-trip, prefix+suffix window")


def test_collision_iff_truncation():
    """The only tokens that fail to invert are the ones that overflow the
    window. This is the exact statement that one number governs both the
    forward collision risk and the reverse decodability."""
    c = KroneckerCodec(CodecConfig(pos_dim=8))
    for t in VOCAB:
        b = t.encode("utf-8")
        ok = c.decode(c.encode(t)) == b
        assert ok == (len(b) <= 8), t
    print("  ok  invertibility fails exactly on window overflow")


def test_head_modes_agree():
    """The manufactured-matrix path and the sparse gather path are the same
    function. If they ever disagree, one of them is not the head we claim."""
    torch.manual_seed(0)
    c = KroneckerCodec(CodecConfig(pos_dim=16))
    emb = KroneckerEmbedding(c, VOCAB, 24)
    h1 = ReverseKroneckerHead(c, VOCAB, 24, tied_to=emb, mode="materialise")
    h2 = ReverseKroneckerHead(c, VOCAB, 24, tied_to=emb, mode="sparse")
    h2.bias = h1.bias
    x = torch.randn(7, 24)
    a, b = h1(x), h2(x)
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()
    print(f"  ok  materialise == sparse (max diff {float((a-b).abs().max()):.2e})")


def test_tied_head_is_input_geometry():
    """When tied, the manufactured output row of token t equals its input
    embedding. That is the sense in which the reverse of Kronecker is weight
    tying performed in code space."""
    torch.manual_seed(0)
    c = KroneckerCodec(CodecConfig(pos_dim=16))
    emb = KroneckerEmbedding(c, VOCAB, 24)
    head = ReverseKroneckerHead(c, VOCAB, 24, tied_to=emb)
    E = head.output_matrix()
    X = emb(torch.arange(len(VOCAB)))
    assert torch.allclose(E, X, atol=1e-5), (E - X).abs().max()
    print("  ok  tied output row == input row, per token")


def test_collisions_tie_logits_forever():
    """Two tokens with the same code get the same logit under every hidden
    state and every value of the projection. No amount of training separates
    them; only the per-token bias offsets them, by a context-independent
    constant."""
    torch.manual_seed(0)
    vocab = ["abcdefgh", "abcdefgz"]        # differ only past a 7-byte window
    c = KroneckerCodec(CodecConfig(pos_dim=7))
    assert c.code_key(vocab[0]) == c.code_key(vocab[1])
    emb = KroneckerEmbedding(c, vocab, 16)
    head = ReverseKroneckerHead(c, vocab, 16, tied_to=emb, use_bias=False)
    for _ in range(5):
        with torch.no_grad():
            emb.W.normal_()
        lg = head(torch.randn(9, 16))
        assert torch.allclose(lg[:, 0], lg[:, 1], atol=1e-5)
    print("  ok  colliding tokens are logit-identical under every projection")


def test_free_decode_spells():
    """The head can spell a byte string with no vocabulary in the loop."""
    c = KroneckerCodec(CodecConfig(pos_dim=32))
    target = "भारत"
    code = c.encode(target)
    got = free_decode(code * 50.0, c)
    assert got == target.encode("utf-8"), got
    print(f"  ok  vocabulary-free decode recovered {target!r}")


def test_rank_parity():
    """rank(A) >= d_model, so the reverse head's achievable logit space has the
    same dimension as a dense head's. Capacity is not what is being traded; the
    basis being fixed by spelling is."""
    import itertools, string
    letters = string.ascii_lowercase
    big = ["".join(p) for p in itertools.product(letters, repeat=2)]      # 676
    r = logit_rank(big, KroneckerCodec(CodecConfig(pos_dim=32)), d_model=24)
    assert r["rank_A"] >= 24, r
    assert r["reverse_head_logit_rank"] == r["dense_head_logit_rank"] == 24, r
    print(f"  ok  rank parity at d_model=24 on V={len(big)}: rank(A)={r['rank_A']}, "
          f"occupied cells={r['occupied_cells']}")


def test_rank_is_capped_by_distinct_codes():
    """And the cap is exactly the number of distinct codes, which is why the
    collision count is the quantity that governs the head's expressiveness."""
    vocab = ["abcdefgh", "abcdefgz", "qqqq", "wwww"]      # first two collide at 7
    r = logit_rank(vocab, KroneckerCodec(CodecConfig(pos_dim=7)), d_model=16)
    assert r["rank_A"] == 3, r
    print("  ok  rank(A) == number of distinct codes (3 of 4 tokens)")


def test_gradient_flows_to_one_matrix():
    torch.manual_seed(0)
    c = KroneckerCodec(CodecConfig(pos_dim=16))
    emb = KroneckerEmbedding(c, VOCAB, 24)
    head = ReverseKroneckerHead(c, VOCAB, 24, tied_to=emb)
    lg = head(emb(torch.arange(len(VOCAB))))
    lg.sum().backward()
    assert emb.W.grad is not None and emb.W.grad.abs().sum() > 0
    trainable = {n for n, p in list(emb.named_parameters()) + list(head.named_parameters())}
    assert trainable == {"W", "bias"}, trainable
    print(f"  ok  exactly two trainable tensors on the token-facing path: {sorted(trainable)}")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
    print(f"\n{len(fns)} invariant checks passed")
