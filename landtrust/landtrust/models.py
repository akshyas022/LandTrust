"""
TMIC-X: calibrated hybrid tree intelligence for land-registration risk scoring.

Channels
    S1  gradient-boosted decision trees   (supervised, HistGradientBoosting)
    S2  bagged randomised trees            (supervised, RandomForest)
    U1  isolation forest                   (unsupervised, fitted on legitimate deeds)
    U2  dense autoencoder reconstruction   (unsupervised, fitted on legitimate deeds)
A logistic meta-learner fitted on a later, disjoint validation period fuses the four
channel scores, which simultaneously stacks and calibrates (Platt scaling) the
output probability.

Baselines reproduce the prior-work configurations: a single entropy decision tree
("TMIC v1", the Tree Mind Intel Classifier of the earlier study) and a dense
autoencoder anomaly detector (the reconstruction-error detector of the second study).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import (HistGradientBoostingClassifier, IsolationForest,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

EPS = 1e-6


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class AutoencoderDetector:
    """Dense autoencoder trained to reconstruct legitimate deeds; score = log MSE."""

    def __init__(self, hidden=(24, 8, 24), seed=0, max_iter=200):
        self.scaler = StandardScaler()
        self.net = MLPRegressor(hidden_layer_sizes=hidden, activation="relu",
                                alpha=1e-4, learning_rate_init=1e-3, max_iter=max_iter,
                                early_stopping=True, n_iter_no_change=10, random_state=seed)

    def fit(self, X):
        Z = self.scaler.fit_transform(X)
        self.net.fit(Z, Z)
        return self

    def score(self, X):
        Z = self.scaler.transform(X)
        R = self.net.predict(Z)
        return np.log(np.mean((Z - R) ** 2, axis=1) + 1e-9)


class IsoDetector:
    def __init__(self, seed=0):
        self.m = IsolationForest(n_estimators=300, max_samples=2048, random_state=seed, n_jobs=2)

    def fit(self, X):
        self.m.fit(X)
        return self

    def score(self, X):
        return -self.m.score_samples(X)   # larger = more anomalous


class TMICX:
    """Hybrid stacked, calibrated risk model."""

    def __init__(self, seed=0, use_supervised=True, use_unsupervised=True, rf_trees=300):
        self.seed = seed
        self.use_sup, self.use_uns = use_supervised, use_unsupervised
        self.hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                                  max_leaf_nodes=31, l2_regularization=1.0,
                                                  class_weight="balanced", random_state=seed)
        self.rf = RandomForestClassifier(n_estimators=rf_trees, min_samples_leaf=2,
                                         max_features="sqrt", class_weight="balanced_subsample",
                                         n_jobs=2, random_state=seed)
        self.iso = IsoDetector(seed)
        self.ae = AutoencoderDetector(seed=seed)
        self.meta = LogisticRegression(C=1.0, max_iter=2000)
        self.meta_scaler = StandardScaler()

    # base channels ------------------------------------------------------------
    def fit_base(self, X, y):
        legit = X[y == 0]
        if self.use_sup:
            self.hgb.fit(X, y)
            self.rf.fit(X, y)
        if self.use_uns:
            self.iso.fit(legit)
            self.ae.fit(legit)
        return self

    def channels(self, X):
        cols = []
        if self.use_sup:
            cols += [_logit(self.hgb.predict_proba(X)[:, 1]), _logit(self.rf.predict_proba(X)[:, 1])]
        if self.use_uns:
            cols += [self.iso.score(X), self.ae.score(X)]
        return np.column_stack(cols)

    # meta-learner (stacking + Platt calibration on a later period) ------------------
    def fit_meta(self, Xv, yv):
        C = self.meta_scaler.fit_transform(self.channels(Xv))
        self.meta.fit(C, yv)
        return self

    def decision_function(self, X):
        C = self.meta_scaler.transform(self.channels(X))
        return self.meta.decision_function(C)

    def predict_proba(self, X):
        return 1 / (1 + np.exp(-self.decision_function(X)))


def baselines(seed=0):
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=3000, class_weight="balanced")),
        "TMIC v1 (single tree)": DecisionTreeClassifier(criterion="entropy", max_depth=8,
                                                       min_samples_leaf=5, random_state=seed),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                class_weight="balanced_subsample",
                                                n_jobs=2, random_state=seed),
        "Gradient-boosted trees": HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, class_weight="balanced", random_state=seed),
    }
