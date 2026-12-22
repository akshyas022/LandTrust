"""Unit tests: python -m pytest -q  (or python tests/test_core.py)"""
import random

import numpy as np

from landtrust.conformal import ConformalTriage, lower_threshold
from landtrust.explain import group_shapley
from landtrust.ledger import (Authority, LandLedger, commit, make_record, merkle_proof,
                              merkle_root, record_digest, verify_proof)


def test_merkle_roundtrip():
    leaves = [str(i).encode() for i in range(37)]
    root = merkle_root(leaves)
    for i in range(37):
        assert verify_proof(leaves[i], merkle_proof(leaves, i), root)
    assert not verify_proof(b"x", merkle_proof(leaves, 3), root)


def test_admission_rules():
    auths = [Authority(n) for n in "ABCD"]
    L = LandLedger(auths, k=3, proposer=auths[0])
    o1, o2, o3 = (commit(s, b"s") for s in ("o1", "o2", "o3"))
    rec = make_record("t1", 7, o1, o2, "d", "clear", 0.1, "m", "e", 0.0)
    d = record_digest(rec)
    assert L.submit(rec, {a.name: a.sign(d) for a in auths[:3]})[0]
    # previous owner tries to sell again -> rejected (double sale)
    rec2 = make_record("t2", 7, o1, o3, "d", "clear", 0.1, "m", "e", 1.0)
    d2 = record_digest(rec2)
    assert L.submit(rec2, {a.name: a.sign(d2) for a in auths[:3]}) == (False, "seller_not_owner")
    # too few endorsements
    rec3 = make_record("t3", 7, o2, o3, "d", "clear", 0.1, "m", "e", 2.0)
    d3 = record_digest(rec3)
    assert L.submit(rec3, {a.name: a.sign(d3) for a in auths[:2]}) == (False, "insufficient_endorsements")
    L.seal(0.0)
    assert L.audit() == []


def test_conformal_coverage_exchangeable():
    rng = np.random.default_rng(0)
    misses = []
    for _ in range(300):
        cal = rng.normal(2, 1, 200)
        new = rng.normal(2, 1, 2000)
        t = lower_threshold(cal, 0.1)
        misses.append(np.mean(new <= t))
    assert np.mean(misses) <= 0.1 + 0.01


def test_group_shapley_additivity():
    X = np.random.default_rng(1).normal(size=(5, 4))
    bg = np.random.default_rng(2).normal(size=(16, 4))
    f = lambda Z: 2 * Z[:, 0] - Z[:, 1] * Z[:, 2] + 0.5 * Z[:, 3]
    phi, base, full, _ = group_shapley(f, X, bg, {"a": ["x0"], "b": ["x1", "x2"], "c": ["x3"]},
                                       ["x0", "x1", "x2", "x3"])
    assert np.allclose(phi.sum(1) + base, full)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
