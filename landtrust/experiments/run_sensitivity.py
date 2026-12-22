"""
(C2) Sensitivity of the main conclusions to simulator assumptions.
Varies fraud prevalence, the rate at which fraudsters adapt and the revenue-record lag.
Usage: python -m experiments.run_sensitivity --seeds 0 1 2
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from experiments.run_ml import ece, split
from landtrust.models import TMICX, baselines
from landtrust.simulator import FEATURES, TYPOLOGIES, generate

OUT = Path("results")
CONFIGS = [
    ("baseline", {}),
    ("prevalence 1%", dict(fraud_rate=0.01)),
    ("prevalence 5%", dict(fraud_rate=0.05)),
    ("slow adaptation (slope 0.2)", dict(soph_slope=0.2)),
    ("fast adaptation (slope 0.6)", dict(soph_slope=0.6)),
    ("short mutation lag (15 d)", dict(mutation_lag_mean=15.0)),
    ("long mutation lag (90 d)", dict(mutation_lag_mean=90.0)),
]


def run(seed, name, kw):
    df = generate(seed, **kw)
    tr, va, ca, te = split(df)
    X = lambda d: d[FEATURES].values.astype(float)
    yte = te.is_fraud_true.values
    m = TMICX(seed=seed, rf_trees=150).fit_base(X(tr), tr.label.values).fit_meta(X(va), va.label.values)
    p = m.predict_proba(X(te))
    hgb = m.hgb.predict_proba(X(te))[:, 1]
    dt = baselines(seed)["TMIC v1 (single tree)"].fit(X(tr), tr.label.values).predict_proba(X(te))[:, 1]
    a, b, c, d = train_test_split(df[FEATURES].values.astype(float), df.label.values, test_size=0.2,
                                  stratify=df.label.values, random_state=seed)
    rs = baselines(seed)["Gradient-boosted trees"].fit(a, c).predict_proba(b)[:, 1]
    # novelty reserve effect on the emergent typology and recall at 5% budget
    pv = m.predict_proba(X(va))
    thr = np.quantile(pv, 0.95)
    rec = float(np.mean(p[yte == 1] >= thr))
    return dict(config=name, seed=seed, fraud_rate_test=float(yte.mean()),
                AUPRC_TMICX=average_precision_score(yte, p), AUPRC_GBT=average_precision_score(yte, hgb),
                AUPRC_TMICv1=average_precision_score(yte, dt), AUPRC_GBT_random_split=average_precision_score(d, rs),
                ECE_TMICX=ece(yte, p), ECE_GBT=ece(yte, hgb), recall_5pct_TMICX=rec,
                double_sale_recall=float(np.mean(p[te.typology.values == 1] >= thr)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    rows = []
    for name, kw in CONFIGS:
        for s in a.seeds:
            t0 = time.time()
            rows.append(run(s, name, kw))
            print(name, s, f"{time.time() - t0:.0f}s", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "sensitivity.csv", index=False)
    print(d.groupby("config").mean(numeric_only=True).round(3).to_string())
