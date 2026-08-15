"""
A verifier that can only emit PASS is not a verifier.

This mutates one field in one artefact, reruns the verifier on a copy, and
asserts the corresponding check flips to FAIL. Then it restores and asserts the
check comes back.
"""

import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rk.verify import verify

SRC = "submission_artifacts"


def result_of(res, cid):
    for c in res["checks"]:
        if c["id"] == cid:
            return c["result"]
    return None


def main():
    if not os.path.exists(os.path.join(SRC, "e1_static_analysis.json")):
        print("  skip  no artifacts yet — run `python run_all.py` first")
        return
    tmp = tempfile.mkdtemp()
    art = os.path.join(tmp, "artifacts")
    shutil.copytree(SRC, art)

    clean = verify(art)
    assert result_of(clean, "collision_count_reproduces") == "PASS", \
        "baseline artefacts do not verify; nothing below is meaningful"
    print("  ok   clean artifacts verify")

    # tamper: claim a better collision rate than the vocabulary supports
    p = os.path.join(art, "e1_static_analysis.json")
    d = json.load(open(p, encoding="utf-8"))
    original = d["collisions_v5_scale"]["prefix_P32"]["collision_rate"]
    d["collisions_v5_scale"]["prefix_P32"]["collision_rate"] = 0.0
    json.dump(d, open(p, "w", encoding="utf-8"))
    tampered = verify(art)
    assert result_of(tampered, "collision_count_reproduces") == "FAIL", \
        "the verifier accepted a fabricated collision rate"
    print(f"  ok   fabricated collision rate 0.0 (real {original}) -> FAIL")

    # tamper: claim the top-k shortcut is exact when it is not
    p8 = os.path.join(art, "e8_topk_trie.json")
    if os.path.exists(p8):
        d8 = json.load(open(p8, encoding="utf-8"))
        d8["exact_match_rate"] = 0.5
        json.dump(d8, open(p8, "w", encoding="utf-8"))
        t2 = verify(art)
        assert result_of(t2, "trie_topk_is_exact") == "FAIL"
        print("  ok   inexact top-k -> FAIL")

    # restore
    d["collisions_v5_scale"]["prefix_P32"]["collision_rate"] = original
    json.dump(d, open(p, "w", encoding="utf-8"))
    if os.path.exists(p8):
        d8["exact_match_rate"] = 1.0
        json.dump(d8, open(p8, "w", encoding="utf-8"))
    restored = verify(art)
    assert result_of(restored, "collision_count_reproduces") == "PASS"
    print("  ok   restored artifacts verify again")
    shutil.rmtree(tmp)
    print("\ntamper detection works")


if __name__ == "__main__":
    main()
