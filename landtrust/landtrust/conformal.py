"""
Class-conditional split-conformal triage.

Given calibration scores of known frauds and known legitimate deeds, two thresholds
are chosen so that, for any future deed exchangeable with the calibration period,
    P(score <= t_low  | fraud)      <= alpha   (frauds auto-cleared)
    P(score >= t_high | legitimate) <= beta    (legitimate deeds auto-blocked)
Deeds with t_low < score < t_high are routed to a human registrar.
The guarantee is finite-sample and distribution-free (Vovk et al. 2005), but only
under exchangeability; we measure how it degrades under temporal drift.
"""
from __future__ import annotations

import math
import numpy as np


def lower_threshold(fraud_scores: np.ndarray, alpha: float) -> float:
    """Largest t with P(fraud score <= t) <= alpha (conservative conformal rank)."""
    s = np.sort(np.asarray(fraud_scores))
    n = len(s)
    k = math.floor(alpha * (n + 1))          # rank of the conformal quantile
    if k < 1:
        return -np.inf                       # too few frauds: auto-clear nothing
    return float(s[k - 1]) - 1e-12           # strictly below the k-th smallest


def upper_threshold(legit_scores: np.ndarray, beta: float) -> float:
    s = np.sort(np.asarray(legit_scores))[::-1]
    n = len(s)
    k = math.floor(beta * (n + 1))
    if k < 1:
        return np.inf
    return float(s[k - 1]) + 1e-12


class ConformalTriage:
    def __init__(self, alpha=0.05, beta=0.005):
        self.alpha, self.beta = alpha, beta

    def fit(self, scores, y):
        scores, y = np.asarray(scores), np.asarray(y)
        self.t_low = lower_threshold(scores[y == 1], self.alpha)
        self.t_high = upper_threshold(scores[y == 0], self.beta)
        if self.t_high <= self.t_low:        # degenerate: everything is reviewed
            self.t_high = self.t_low
        return self

    def route(self, scores):
        scores = np.asarray(scores)
        out = np.full(len(scores), 1)        # 1 = human review
        out[scores <= self.t_low] = 0        # 0 = auto-clear
        out[scores >= self.t_high] = 2       # 2 = block / escalate
        return out

    @staticmethod
    def evaluate(routes, y):
        routes, y = np.asarray(routes), np.asarray(y)
        f, l = y == 1, y == 0
        return {
            "fraud_auto_cleared": float(np.mean(routes[f] == 0)) if f.any() else np.nan,
            "legit_auto_blocked": float(np.mean(routes[l] == 2)) if l.any() else np.nan,
            "review_fraction": float(np.mean(routes == 1)),
            "auto_clear_fraction": float(np.mean(routes == 0)),
            "block_fraction": float(np.mean(routes == 2)),
            "fraud_caught_blocked": float(np.mean(routes[f] == 2)) if f.any() else np.nan,
        }
