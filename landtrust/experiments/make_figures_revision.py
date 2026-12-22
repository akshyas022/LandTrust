"""Figures for the robustness analyses added in revision (F13, F14).
Usage: python -m experiments.make_figures_revision"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import make_figures as mf
from experiments.make_figures import C, MM, R, panel, save

plt.rcParams.update(mf.plt.rcParams)


def f13_ai_robustness():
    alt = pd.read_csv(R / "alt_ensembles.csv")
    cf = pd.read_csv(R / "conformal_sensitivity.csv")
    se = pd.read_csv(R / "sensitivity.csv")
    fig, axs = plt.subplots(2, 2, figsize=(180 * MM, 120 * MM), gridspec_kw=dict(wspace=0.5, hspace=0.62))
    axs = axs.ravel()
    ax = axs[0]
    lab = {"TMIC-X (logistic stacking)": "TMIC-X", "Soft vote (S1+S2)": "Soft vote",
           "Single GBT + isotonic calibration": "GBT + isotonic", "Feature augmentation (GBT + U1,U2 scores)": "GBT + anomaly features",
           "Boosted-tree stacking (non-linear meta)": "Non-linear meta"}
    g = alt[alt.model.isin(lab)].groupby("model")[["AUPRC", "ECE"]].agg(["mean", "std"])
    for mname, row in g.iterrows():
        col = C["blue"] if "TMIC-X" in mname else C["gray"]
        ax.errorbar(row[("ECE", "mean")], row[("AUPRC", "mean")], xerr=row[("ECE", "std")], yerr=row[("AUPRC", "std")],
                    fmt="o", ms=4, color=col, elinewidth=0.6, capsize=1.5)
        off = {"TMIC-X": (0.002, 0.003, "left"), "Soft vote": (0.002, 0.002, "left"), "GBT + isotonic": (0.002, -0.002, "left"),
               "Non-linear meta": (0.002, 0.0015, "left"), "GBT + anomaly features": (0.0, -0.0045, "center")}[lab[mname]]
        ax.text(row[("ECE", "mean")] + off[0], row[("AUPRC", "mean")] + off[1], lab[mname], fontsize=5.6, ha=off[2])
    ax.set_xlabel("Expected calibration error (lower is better)"), ax.set_ylabel("AUPRC (higher is better)")
    ax.set_xlim(0, 0.07), ax.set_ylim(0.685, 0.745)
    ax.text(0.98, 0.04, "rank average: AUPRC 0.54 (off scale)", transform=ax.transAxes, ha="right", fontsize=5.4, color="#555")
    panel(ax, "a")

    ax = axs[1]
    d = cf[cf.experiment == "label delay"].groupby(["alpha", "delay_days"]).fraud_auto_cleared.agg(["mean", "std"]).reset_index()
    for a, col in [(0.02, C["blue"]), (0.05, C["orange"])]:
        x = d[d.alpha == a]
        ax.errorbar(x.delay_days, x["mean"], yerr=x["std"], color=col, marker="o", ms=2.5, lw=1, capsize=1.2,
                    elinewidth=0.5, label=f"α = {a:.2f}")
        ax.axhline(a, color=col, lw=0.6, ls="--")
    ax.set_xlabel("Label delay (days)"), ax.set_ylabel("Frauds auto-cleared (realised)")
    ax.set_xticks([30, 90, 180, 365]), ax.set_ylim(0, None)
    ax.legend(loc="upper left", handlelength=1.2)
    ax.text(370, 0.052, "targets (dashed)", fontsize=5.2, color="#555", ha="right")
    panel(ax, "b")

    ax = axs[2]
    sub = cf[(cf.alpha == 0.05) & cf.experiment.isin(["missing fraud labels", "missing fraud labels (not at random)"])]
    g2 = sub.groupby(["experiment", "missing_label_rate"]).fraud_auto_cleared.agg(["mean", "std"]).reset_index()
    for e, col, lab_ in [("missing fraud labels", C["aqua"], "missing at random"),
                         ("missing fraud labels (not at random)", C["red"], "least detectable frauds missing")]:
        x = g2[g2.experiment == e]
        if e != "missing fraud labels":
            base = g2[(g2.experiment == "missing fraud labels") & (g2.missing_label_rate == 0)]
            x = pd.concat([base.assign(experiment=e), x])
        ax.errorbar(x.missing_label_rate, x["mean"], yerr=x["std"], color=col, marker="o", ms=2.5, lw=1,
                    capsize=1.2, elinewidth=0.5, label=lab_)
    ax.axhline(0.05, color=C["ink"], lw=0.6, ls="--")
    ax.set_xlabel("Share of frauds never labelled"), ax.set_ylabel("Frauds auto-cleared (α = 0.05)")
    ax.set_ylim(0, None), ax.legend(loc="upper left", handlelength=1.2)
    panel(ax, "c")

    ax = axs[3]
    order = ["baseline", "prevalence 1%", "prevalence 5%", "slow adaptation (slope 0.2)", "fast adaptation (slope 0.6)",
             "short mutation lag (15 d)", "long mutation lag (90 d)"]
    g3 = se.groupby("config")[["AUPRC_TMICX", "AUPRC_TMICv1", "AUPRC_GBT_random_split"]].mean().reindex(order)
    y = np.arange(len(order))
    w = 0.27
    for j, (c_, col, l_) in enumerate([("AUPRC_GBT_random_split", C["light"], "GBT, random split"),
                                       ("AUPRC_TMICX", C["blue"], "TMIC-X, temporal"),
                                       ("AUPRC_TMICv1", C["orange"], "TMIC v1, temporal")]):
        ax.barh(y + (j - 1) * w, g3[c_], height=w * 0.92, color=col, label=l_,
                edgecolor=C["ink"] if j == 0 else col, lw=0.3)
    ax.set_yticks(y, ["Baseline", "Prevalence 1%", "Prevalence 5%", "Slow adaptation", "Fast adaptation",
                      "Mutation lag 15 d", "Mutation lag 90 d"])
    ax.invert_yaxis(), ax.set_xlim(0, 1), ax.set_xlabel("AUPRC (mean of 3 seeds)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.28), ncol=3, handlelength=1, fontsize=5.4)
    panel(ax, "d")
    save(fig, "F13_ai_robustness")


def f14_ledger_robustness():
    co = pd.read_csv(R / "ledger_collusion_correlated.csv")
    rep = pd.read_csv(R / "ledger_replicated.csv")
    fig, axs = plt.subplots(1, 4, figsize=(180 * MM, 52 * MM), gridspec_kw=dict(wspace=0.7))
    ax = axs[0]
    an = co[co.analytic.notna() & (co.n == 4) & (co.p == 0.10)]
    mc = co[co.monte_carlo_ledger.notna()]
    for k, col in [(2, C["orange"]), (3, C["blue"]), (4, C["green"])]:
        x = an[an.k == k]
        ax.plot(x.rho, x.analytic, marker="o", ms=2.5, lw=1, color=col, label=f"k = {k}")
        m = mc[mc.k == k]
        ax.scatter(m.rho, m.monte_carlo_ledger.replace(0, np.nan), marker="x", s=12, color=col, lw=0.7)
    ax.set_yscale("log"), ax.set_xlabel("Compromise correlation ρ"), ax.set_ylabel("P(fraudulent record endorsed)")
    ax.set_title("n = 4, p = 0.10", fontsize=6.2, loc="right")
    ax.legend(loc="lower right", handlelength=1.2)
    panel(ax, "a")
    ax = axs[1]
    for (n, k), col, ls in [((4, 3), C["blue"], "-"), ((7, 5), C["violet"], "-"), ((7, 4), C["violet"], "--")]:
        x = co[co.analytic.notna() & (co.n == n) & (co.k == k) & (co.p == 0.10)]
        ax.plot(x.rho, x.analytic, marker="o", ms=2.5, lw=1, color=col, ls=ls, label=f"{k} of {n}")
    ax.set_yscale("log"), ax.set_xlabel("Compromise correlation ρ"), ax.set_ylabel("P(fraudulent record endorsed)")
    ax.set_title("committee size, p = 0.10", fontsize=6.2, loc="right")
    ax.legend(loc="lower right", handlelength=1.2)
    panel(ax, "b")
    ax = axs[2]
    for tot, col in [(2048, C["aqua"]), (8192, C["blue"])]:
        x = rep[rep.records == tot]
        ax.plot(x.replicas, x.throughput_tps, marker="o", ms=2.5, lw=1, color=col, label=f"{tot:,} records")
    ax.set_xlabel("Replica processes"), ax.set_ylabel("Committed records s$^{-1}$"), ax.set_xticks([1, 4, 7])
    ax.set_ylim(0, None), ax.legend(loc="lower left", handlelength=1.2)
    panel(ax, "c")
    ax = axs[3]
    x = rep[rep.records == 8192]
    ax.plot(x.replicas, x.block_latency_ms_median, marker="o", ms=2.5, lw=1, color=C["blue"], label="median")
    ax.plot(x.replicas, x.block_latency_ms_p95, marker="s", ms=2.5, lw=1, color=C["red"], label="95th percentile")
    ax.set_xlabel("Replica processes"), ax.set_ylabel("Block commit latency (ms, 256 records)"), ax.set_xticks([1, 4, 7])
    ax.set_ylim(0, None), ax.legend(loc="upper left", handlelength=1.2)
    panel(ax, "d")
    save(fig, "F14_ledger_robustness")


if __name__ == "__main__":
    f13_ai_robustness()
    f14_ledger_robustness()
    print("ok")
