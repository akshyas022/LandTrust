"""
Exact interventional Shapley values over feature *groups*.

For G groups we enumerate all 2^G coalitions. The value of a coalition S for an
instance x is E_b[f(x_S, b_{~S})], the model output with features outside S drawn
from a background sample b (interventional / marginal expectation, Janzing et al.
2020). With G = 8 this is exact (no sampling error beyond the background).
Explanations are on the log-odds scale so contributions add to the logit.
"""
from __future__ import annotations

import itertools
import math
import numpy as np


def group_shapley(f, X, background, groups: dict, feature_names: list):
    names = list(groups)
    G = len(names)
    idx = [np.array([feature_names.index(c) for c in groups[g]]) for g in names]
    n, B = len(X), len(background)
    coalitions = list(itertools.product([0, 1], repeat=G))
    values = np.zeros((len(coalitions), n))
    for ci, mask in enumerate(coalitions):
        Z = np.repeat(background[None, :, :], n, axis=0).copy()   # n x B x d
        for g, on in enumerate(mask):
            if on:
                Z[:, :, idx[g]] = X[:, None, idx[g]]
        values[ci] = f(Z.reshape(n * B, -1)).reshape(n, B).mean(axis=1)
    pos = {m: i for i, m in enumerate(coalitions)}
    phi = np.zeros((n, G))
    for g in range(G):
        for mask in coalitions:
            if mask[g]:
                continue
            s = sum(mask)
            w = math.factorial(s) * math.factorial(G - s - 1) / math.factorial(G)
            with_g = list(mask)
            with_g[g] = 1
            phi[:, g] += w * (values[pos[tuple(with_g)]] - values[pos[mask]])
    base = values[pos[tuple([0] * G)]]
    full = values[pos[tuple([1] * G)]]
    return phi, base, full, names
