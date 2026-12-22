"""
Novelty reserve: reserve a fraction r of the alert budget for the label-free autoencoder
channel. Measures the trade-off between in-distribution recall and recall on unseen
typologies (leave-one-typology-out and the emergent typology).
Usage: python -m experiments.run_novelty --seeds 0 1 2
NOTE: this fusion rule was proposed after observing the leave-one-typology-out results;
r is reported as a full sweep rather than a tuned value.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from landtrust.models import TMICX
from landtrust.simulator import FEATURES, TYPOLOGIES, generate

OUT = Path("results")
BUDGET = 0.05
RESERVES = [0.0, 0.1, 0.2, 0.3, 0.4]


def reserve_flags(p_val, a_val, p_te, a_te, r, budget=BUDGET):
    t1 = np.quantile(p_val, 1 - (1 - r) * budget)
    rest = p_val < t1
    need = budget * len(p_val) - (~rest).sum()
    if r == 0 or need <= 0:
        return p_te >= t1
    t2 = np.sort(a_val[rest])[::-1][int(need) - 1]
    return (p_te >= t1) | (a_te >= t2)


def run(seed):
    df = generate(seed)
    tr, va, te = df[df.year <= 2020], df[df.year == 2021], df[df.year >= 2023]
    X = lambda d: d[FEATURES].values.astype(float)
    rows = []
    for held in [None] + list(range(1, 7)):
        ktr = tr.typology.values != held if held else np.ones(len(tr), bool)
        kva = va.typology.values != held if held else np.ones(len(va), bool)
        m = TMICX(seed=seed, rf_trees=150).fit_base(X(tr)[ktr], tr.label.values[ktr])
        m.fit_meta(X(va)[kva], va.label.values[kva])
        pv, pt = m.predict_proba(X(va)[kva]), m.predict_proba(X(te))
        av, at = m.ae.score(X(va)[kva]), m.ae.score(X(te))
        y, typ = te.is_fraud_true.values, te.typology.values
        for r in RESERVES:
            f = reserve_flags(pv, av, pt, at, r)
            base = dict(seed=seed, reserve=r, held_out=TYPOLOGIES[held] if held else "none",
                        alert_rate=float(f.mean()))
            if held:
                rows.append(dict(base, metric="recall_unseen", value=float(f[typ == held].mean())))
            else:
                rows.append(dict(base, metric="recall_all", value=float(f[y == 1].mean())))
                rows.append(dict(base, metric="recall_known", value=float(f[(y == 1) & (typ != 7)].mean())))
                rows.append(dict(base, metric="recall_emergent", value=float(f[typ == 7].mean())))
                rows.append(dict(base, metric="precision", value=float(y[f].mean())))
    print("seed", seed, "done", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    rows = sum((run(s) for s in a.seeds), [])
    pd.DataFrame(rows).to_csv(OUT / "novelty_reserve.csv", index=False)
    d = pd.DataFrame(rows)
    print(d.groupby(["metric", "reserve"]).value.mean().unstack().round(3))
