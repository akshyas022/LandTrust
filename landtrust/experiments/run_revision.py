"""
Experiments added in response to reviewers.
  (C3) alternative ensemble designs vs TMIC-X
  (C5) conformal triage under label delay, label incompleteness and window length
Usage: python -m experiments.run_revision --seeds 0 1 2 3 4
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.run_ml import best_f1_threshold, ece, recall_at_fpr, split
from landtrust.conformal import ConformalTriage
from landtrust.models import TMICX
from landtrust.simulator import FEATURES, generate

OUT = Path("results")


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def evaluate(name, sv, st, yv, yt, prob, seed):
    from sklearn.metrics import f1_score
    thr = best_f1_threshold(yv, sv)
    return dict(model=name, seed=seed, AUPRC=average_precision_score(yt, st), AUROC=roc_auc_score(yt, st),
                Recall_at_1pctFPR=recall_at_fpr(yt, st, 0.01), F1=f1_score(yt, st >= thr),
                ECE=ece(yt, st) if prob else np.nan)


def run(seed):
    t0 = time.time()
    df = generate(seed)
    tr, va, ca, te = split(df)
    X = lambda d: d[FEATURES].values.astype(float)
    Xtr, Xva, Xca, Xte = X(tr), X(va), X(ca), X(te)
    ytr, yva, yca, yte = tr.label.values, va.label.values, ca.label.values, te.is_fraud_true.values
    rows = []

    m = TMICX(seed=seed).fit_base(Xtr, ytr).fit_meta(Xva, yva)
    Cva, Cte = m.channels(Xva), m.channels(Xte)
    pv, pt = m.predict_proba(Xva), m.predict_proba(Xte)
    rows.append(evaluate("TMIC-X (logistic stacking)", pv, pt, yva, yte, True, seed))

    # (a) soft vote of the two supervised ensembles
    sv = 0.5 * (m.hgb.predict_proba(Xva)[:, 1] + m.rf.predict_proba(Xva)[:, 1])
    st = 0.5 * (m.hgb.predict_proba(Xte)[:, 1] + m.rf.predict_proba(Xte)[:, 1])
    rows.append(evaluate("Soft vote (S1+S2)", sv, st, yva, yte, True, seed))
    # (b) label-free rank average of all four channels
    def rankavg(C):
        return np.mean([rankdata(C[:, j]) / len(C) for j in range(4)], axis=0)
    rows.append(evaluate("Rank average (S1+S2+U1+U2)", rankavg(Cva), rankavg(Cte), yva, yte, False, seed))
    # (c) feature augmentation with anomaly scores (unsupervised-as-features)
    aug = lambda Xs: np.column_stack([Xs, m.iso.score(Xs), m.ae.score(Xs)])
    fa = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, class_weight="balanced",
                                        random_state=seed).fit(aug(Xtr), ytr)
    rows.append(evaluate("Feature augmentation (GBT + U1,U2 scores)", fa.predict_proba(aug(Xva))[:, 1],
                         fa.predict_proba(aug(Xte))[:, 1], yva, yte, True, seed))
    # (d) non-linear stacking: boosted-tree meta-learner on the four channels
    meta_gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=8,
                                             random_state=seed).fit(Cva, yva)
    # fitted and evaluated on validation would be optimistic for thresholding; use calibration year for threshold
    Cca = m.channels(Xca)
    rows.append(evaluate("Boosted-tree stacking (non-linear meta)", meta_gb.predict_proba(Cca)[:, 1],
                         meta_gb.predict_proba(Cte)[:, 1], yca, yte, True, seed))
    # (e) single boosted model + isotonic calibration on validation
    hv, ht = m.hgb.predict_proba(Xva)[:, 1], m.hgb.predict_proba(Xte)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(hv, yva)
    rows.append(evaluate("Single GBT + isotonic calibration", iso.predict(hv), iso.predict(ht), yva, yte, True, seed))

    # ---------------- conformal sensitivity ----------------
    cf = []
    pool = pd.concat([va, ca, te])
    lpool = logit(np.concatenate([pv, m.predict_proba(Xca), pt]))
    dpool = pool.day.values
    yrec = pool.label.values.copy()
    is_fraud_rec = yrec == 1
    rng = np.random.default_rng(seed + 100)
    lte, tdays = logit(pt), te.day.values
    months = np.arange(np.floor(tdays.min() / 30.4) * 30.4, tdays.max() + 1, 30.4)

    def rolling(alpha, delay, window, miss, mnar=False):
        y_obs = yrec.copy()
        if mnar:   # the least detectable (lowest-scoring) frauds are the ones never labelled
            cut = np.quantile(lpool[is_fraud_rec], miss) if miss > 0 else -np.inf
            drop = is_fraud_rec & (lpool < cut)
        else:
            drop = is_fraud_rec & (rng.random(len(y_obs)) < miss)     # frauds never labelled at random
        y_obs[drop] = 0
        routes = np.empty(len(te), int)
        for m0 in months:
            inm = (tdays >= m0) & (tdays < m0 + 30.4)
            if not inm.any():
                continue
            win = (dpool >= m0 - delay - window) & (dpool < m0 - delay)
            ctr = ConformalTriage(alpha=alpha, beta=0.005).fit(lpool[win], y_obs[win])
            routes[inm] = ctr.route(lte[inm])
        r = ConformalTriage.evaluate(routes, yte)
        r.update(alpha=alpha, delay_days=delay, window_days=window, missing_label_rate=miss, seed=seed)
        return r

    for alpha in (0.02, 0.05):
        for delay in (30, 90, 180, 365):
            cf.append(dict(rolling(alpha, delay, 365, 0.0), experiment="label delay"))
        for miss in (0.0, 0.1, 0.3, 0.5):
            cf.append(dict(rolling(alpha, 90, 365, miss), experiment="missing fraud labels"))
        for miss in (0.1, 0.3):
            cf.append(dict(rolling(alpha, 90, 365, miss, mnar=True), experiment="missing fraud labels (not at random)"))
        for window in (182, 365, 730):
            cf.append(dict(rolling(alpha, 90, window, 0.0), experiment="window length"))
    print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    return rows, cf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    R1, R2 = [], []
    for s in a.seeds:
        r1, r2 = run(s)
        R1 += r1
        R2 += r2
    pd.DataFrame(R1).to_csv(OUT / "alt_ensembles.csv", index=False)
    pd.DataFrame(R2).to_csv(OUT / "conformal_sensitivity.csv", index=False)
    d = pd.DataFrame(R1)
    print(d.groupby("model")[["AUPRC", "AUROC", "Recall_at_1pctFPR", "F1", "ECE"]].agg(["mean", "std"]).round(3).to_string())
    c = pd.DataFrame(R2)
    print(c.groupby(["experiment", "alpha", "delay_days", "window_days", "missing_label_rate"])[["fraud_auto_cleared", "review_fraction"]].mean().round(3).to_string())
