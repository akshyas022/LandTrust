"""Group-Shapley explanations of TMIC-X (seed 0). Usage: python -m experiments.run_explain"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from landtrust.explain import group_shapley
from landtrust.simulator import FEATURE_GROUPS, FEATURES, TYPOLOGIES

OUT = Path("results")
model = pickle.load(open(OUT / "tmicx_seed0.pkl", "rb"))
df = pd.read_csv(OUT / "simulated_registry_seed0.csv.gz")
rng = np.random.default_rng(0)
tr = df[df.year <= 2020]
te = df[df.year >= 2023]
bg = tr[FEATURES].values[rng.choice(len(tr), 48, replace=False)].astype(float)

fr = te[te.is_fraud_true == 1]
fr = pd.concat([g.sample(min(len(g), 25), random_state=0) for _, g in fr.groupby("typology")])
lg = te[te.is_fraud_true == 0].sample(50, random_state=0)
sample = pd.concat([fr, lg])
X = sample[FEATURES].values.astype(float)
phi, base, full, names = group_shapley(model.decision_function, X, bg, FEATURE_GROUPS, FEATURES)
res = pd.DataFrame(phi, columns=names)
res["base"], res["logit"] = base, full
res["typology"] = sample.typology.map(TYPOLOGIES).values
res["p"] = 1 / (1 + np.exp(-full))
res.to_csv(OUT / "shapley_groups.csv", index=False)
print(res.groupby("typology")[names].mean().round(2).to_string())
print("max additivity error", np.abs(phi.sum(1) + base - full).max())
