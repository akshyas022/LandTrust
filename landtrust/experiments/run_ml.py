"""
Main ML experiments. Usage: python -m experiments.run_ml --seeds 0 1 2 3 4
Writes results/*.csv and results/scores_seed0.npz.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from landtrust.conformal import ConformalTriage
from landtrust.models import TMICX, AutoencoderDetector, IsoDetector, baselines
from landtrust.simulator import FEATURES, TYPOLOGIES, generate

OUT = Path("results")
OUT.mkdir(exist_ok=True)


def ece(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    idx = np.digitize(p, edges[1:-1])
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def recall_at_fpr(y, s, fpr_target=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_target, fpr, tpr))


def best_f1_threshold(y, s):
    qs = np.unique(np.quantile(s, np.linspace(0.80, 0.999, 300)))
    f = [f1_score(y, s >= q, zero_division=0) for q in qs]
    return float(qs[int(np.argmax(f))])


def budget_threshold(s_val, budget=0.05):
    return float(np.quantile(s_val, 1 - budget))


def metrics(y, s, thr, prob=None):
    yhat = s >= thr
    out = dict(AUPRC=average_precision_score(y, s), AUROC=roc_auc_score(y, s),
               F1=f1_score(y, yhat, zero_division=0),
               Precision=precision_score(y, yhat, zero_division=0),
               Recall=recall_score(y, yhat, zero_division=0),
               Recall_at_1pctFPR=recall_at_fpr(y, s, 0.01))
    if prob is not None:
        out["Brier"] = brier_score_loss(y, prob)
        out["ECE"] = ece(y, prob)
    return out


def split(df):
    tr = df[df.year <= 2020]
    va = df[df.year == 2021]
    ca = df[df.year == 2022]
    te = df[df.year >= 2023]
    return tr, va, ca, te


def run_seed(seed, do_loto=False):
    t0 = time.time()
    df = generate(seed)
    tr, va, ca, te = split(df)
    feats = FEATURES
    Xtr, Xva, Xca, Xte = (d[feats].values.astype(float) for d in (tr, va, ca, te))
    ytr, yva, yca = tr.label.values, va.label.values, ca.label.values
    yte = te.is_fraud_true.values                   # evaluate against ground truth
    rows, typ_rows = [], []
    budget = 0.05

    def record(name, s_va, s_te, prob_te=None, group="model"):
        thr = best_f1_threshold(yva, s_va)
        m = metrics(yte, s_te, thr, prob_te)
        bthr = budget_threshold(s_va, budget)
        m["Recall_at_5pct_alerts"] = recall_score(yte, s_te >= bthr, zero_division=0)
        m.update(model=name, seed=seed, group=group)
        rows.append(m)
        for k in range(1, 8):
            mk = te.typology.values == k
            if mk.any():
                typ_rows.append(dict(model=name, seed=seed, typology=TYPOLOGIES[k],
                                     recall=float(np.mean(s_te[mk] >= bthr)), n=int(mk.sum())))
        return thr

    # ---- baselines ---------------------------------------------------------
    for name, m in baselines(seed).items():
        m.fit(Xtr, ytr)
        p_va, p_te = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
        record(name, p_va, p_te, p_te)
    iso = IsoDetector(seed).fit(Xtr[ytr == 0])
    record("Isolation forest (unsup.)", iso.score(Xva), iso.score(Xte))
    ae = AutoencoderDetector(seed=seed).fit(Xtr[ytr == 0])
    record("Autoencoder (unsup.)", ae.score(Xva), ae.score(Xte))

    # ---- TMIC-X -------------------------------------------------------------
    model = TMICX(seed=seed).fit_base(Xtr, ytr)
    Cva, Cca, Cte = model.channels(Xva), model.channels(Xca), model.channels(Xte)
    model.fit_meta(Xva, yva)
    p_va, p_ca, p_te = model.predict_proba(Xva), model.predict_proba(Xca), model.predict_proba(Xte)
    record("TMIC-X (proposed)", p_va, p_te, p_te)

    # channel ablations (meta re-fitted on subsets of channels)
    def meta_on(cols, name):
        sc = StandardScaler().fit(Cva[:, cols])
        lr = LogisticRegression(max_iter=2000).fit(sc.transform(Cva[:, cols]), yva)
        pv = lr.predict_proba(sc.transform(Cva[:, cols]))[:, 1]
        pt = lr.predict_proba(sc.transform(Cte[:, cols]))[:, 1]
        record(name, pv, pt, pt, group="ablation")
    meta_on([0, 1], "TMIC-X without unsupervised channels")
    meta_on([2, 3], "TMIC-X without supervised channels")
    # uncalibrated: plain average of the two supervised probabilities
    pv = 0.5 * (model.hgb.predict_proba(Xva)[:, 1] + model.rf.predict_proba(Xva)[:, 1])
    pt = 0.5 * (model.hgb.predict_proba(Xte)[:, 1] + model.rf.predict_proba(Xte)[:, 1])
    record("TMIC-X without meta-calibration", pv, pt, pt, group="ablation")
    # feature-family ablations (retrain)
    for drop_name, drop in [("graph features", ["cycle_3hop", "pair_repeat"]),
                            ("registry-consistency features",
                             ["owner_record_match", "mutation_pending", "seller_prior_deed_same_parcel"])]:
        keep = [i for i, f in enumerate(feats) if f not in drop]
        mm = TMICX(seed=seed).fit_base(Xtr[:, keep], ytr).fit_meta(Xva[:, keep], yva)
        pv, pt = mm.predict_proba(Xva[:, keep]), mm.predict_proba(Xte[:, keep])
        record(f"TMIC-X without {drop_name}", pv, pt, pt, group="ablation")

    # ---- random split (prior-work protocol) vs temporal split -----------------
    rs_rows = []
    Xall, yall = df[feats].values.astype(float), df.label.values
    a_tr, a_te, b_tr, b_te = train_test_split(Xall, yall, test_size=0.2, stratify=yall, random_state=seed)
    for name in ["TMIC v1 (single tree)", "Gradient-boosted trees"]:
        m = baselines(seed)[name]
        m.fit(a_tr, b_tr)
        s = m.predict_proba(a_te)[:, 1]
        rs_rows.append(dict(model=name, seed=seed, protocol="random 80/20 split",
                            AUPRC=average_precision_score(b_te, s), AUROC=roc_auc_score(b_te, s),
                            Accuracy=float(np.mean((s >= 0.5) == b_te))))
        m2 = baselines(seed)[name].fit(Xtr, ytr)
        s2 = m2.predict_proba(Xte)[:, 1]
        rs_rows.append(dict(model=name, seed=seed, protocol="temporal split",
                            AUPRC=average_precision_score(yte, s2), AUROC=roc_auc_score(yte, s2),
                            Accuracy=float(np.mean((s2 >= 0.5) == yte))))

    # ---- conformal triage -------------------------------------------------------
    cf_rows = []
    lg = np.log(np.clip(p_ca, 1e-9, 1)) - np.log(np.clip(1 - p_ca, 1e-9, 1))
    lte = np.log(np.clip(p_te, 1e-9, 1)) - np.log(np.clip(1 - p_te, 1e-9, 1))
    rng = np.random.default_rng(seed)
    half = rng.random(len(te)) < 0.5
    yte_rec = te.label.values
    for alpha in [0.01, 0.02, 0.05, 0.10, 0.20]:
        ct = ConformalTriage(alpha=alpha, beta=0.005).fit(lg, yca)
        r = ConformalTriage.evaluate(ct.route(lte), yte)
        r.update(alpha=alpha, seed=seed, setting="temporal (calibrate 2022, test 2023-24)")
        cf_rows.append(r)
        # exchangeable control: calibrate and test on random halves of 2023-24
        ct2 = ConformalTriage(alpha=alpha, beta=0.005).fit(lte[half], yte_rec[half])
        r2 = ConformalTriage.evaluate(ct2.route(lte[~half]), yte[~half])
        r2.update(alpha=alpha, seed=seed, setting="exchangeable control (random halves of 2023-24)")
        cf_rows.append(r2)
        # rolling recalibration: each test month is calibrated on the 12 months of
        # labelled deeds that end 90 days before it (fraud labels arrive with delay)
        pool = pd.concat([va, ca, te])
        lpool = np.concatenate([np.log(np.clip(p_va, 1e-9, 1)) - np.log(np.clip(1 - p_va, 1e-9, 1)), lg, lte])
        dpool, ypool_rec = pool.day.values, pool.label.values
        routes = np.empty(len(te), int)
        tdays = te.day.values
        for m0 in np.arange(np.floor(tdays.min() / 30.4) * 30.4, tdays.max() + 1, 30.4):
            inm = (tdays >= m0) & (tdays < m0 + 30.4)
            if not inm.any():
                continue
            win = (dpool >= m0 - 90 - 365) & (dpool < m0 - 90)
            ctr = ConformalTriage(alpha=alpha, beta=0.005).fit(lpool[win], ypool_rec[win])
            routes[inm] = ctr.route(lte[inm])
        r3 = ConformalTriage.evaluate(routes, yte)
        r3.update(alpha=alpha, seed=seed, setting="rolling recalibration (12-month window, 90-day label delay)")
        cf_rows.append(r3)

    # ---- performance over time (half-years) -------------------------------------
    drift_rows = []
    hgb = model.hgb
    for d, nm in [(ca, "2022"), (te, None)]:
        for (yr, h), g in d.groupby([d.year, (d.day % 365) >= 182]):
            Xg = g[feats].values.astype(float)
            yg = g.is_fraud_true.values
            if yg.sum() < 5:
                continue
            drift_rows.append(dict(seed=seed, period=f"{yr}H{int(h) + 1}",
                                   TMICX=average_precision_score(yg, model.predict_proba(Xg)),
                                   HGB=average_precision_score(yg, hgb.predict_proba(Xg)[:, 1]),
                                   fraud_rate=float(yg.mean())))

    # ---- leave-one-typology-out -----------------------------------------------------
    loto_rows = []
    if do_loto:
        for k in range(1, 7):
            keep_tr = tr.typology.values != k
            keep_va = va.typology.values != k
            mk = TMICX(seed=seed, rf_trees=150).fit_base(Xtr[keep_tr], ytr[keep_tr])
            mk.fit_meta(Xva[keep_va], yva[keep_va])
            target = te.typology.values == k
            for nm, sv, st in [
                ("TMIC-X (proposed)", mk.predict_proba(Xva[keep_va]), mk.predict_proba(Xte)),
                ("Gradient-boosted trees", mk.hgb.predict_proba(Xva[keep_va])[:, 1], mk.hgb.predict_proba(Xte)[:, 1]),
                ("Autoencoder (unsup.)", mk.ae.score(Xva[keep_va]), mk.ae.score(Xte)),
            ]:
                thr = budget_threshold(sv, budget)
                loto_rows.append(dict(seed=seed, held_out=TYPOLOGIES[k], model=nm,
                                      recall=float(np.mean(st[target] >= thr)),
                                      n=int(target.sum())))

    # ---- save scores for figures --------------------------------------------------
    if seed == 0:
        np.savez_compressed(OUT / "scores_seed0.npz", y_test=yte, typ_test=te.typology.values,
                            p_tmicx=p_te, p_tmicx_val=p_va, y_val=yva,
                            p_hgb=model.hgb.predict_proba(Xte)[:, 1],
                            p_rf=model.rf.predict_proba(Xte)[:, 1],
                            s_ae=Cte[:, 3], s_iso=Cte[:, 2],
                            p_uncal=0.5 * (model.hgb.predict_proba(Xte)[:, 1] + model.rf.predict_proba(Xte)[:, 1]),
                            meta_coef=model.meta.coef_.ravel(), meta_int=model.meta.intercept_)
        import pickle
        with open(OUT / "tmicx_seed0.pkl", "wb") as fh:
            pickle.dump(model, fh)
        df.to_parquet(OUT / "simulated_registry_seed0.parquet") if _has_parquet() else \
            df.to_csv(OUT / "simulated_registry_seed0.csv.gz", index=False)
        stats = dict(n_rows=len(df), n_train=len(tr), n_val=len(va), n_cal=len(ca), n_test=len(te),
                     fraud_rate_true=float(df.is_fraud_true.mean()),
                     fraud_rate_recorded=float(df.label.mean()),
                     undiscovered=int(((df.is_fraud_true == 1) & (df.label == 0)).sum()),
                     typology_counts=df.typology.map(TYPOLOGIES).value_counts().to_dict(),
                     test_frauds=int(yte.sum()), test_typology_counts=te.typology.map(TYPOLOGIES).value_counts().to_dict())
        json.dump(stats, open(OUT / "dataset_stats_seed0.json", "w"), indent=2)
    print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    return rows, typ_rows, rs_rows, cf_rows, drift_rows, loto_rows


def _has_parquet():
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--loto-seeds", type=int, nargs="*", default=[0, 1, 2])
    a = ap.parse_args()
    acc = [[] for _ in range(6)]
    for s in a.seeds:
        res = run_seed(s, do_loto=s in a.loto_seeds)
        for i, r in enumerate(res):
            acc[i] += r
    names = ["metrics", "typology_recall", "random_vs_temporal", "conformal", "drift", "loto"]
    for n, rows in zip(names, acc):
        if rows:
            pd.DataFrame(rows).to_csv(OUT / f"{n}.csv", index=False)
    print("all done")
