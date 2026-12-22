"""Nature-style figures from results/*.csv. Usage: python -m experiments.make_figures"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

R, F = Path("results"), Path("figures")
F.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7, "axes.titlesize": 7,
    "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 400, "pdf.fonttype": 42,
})
C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600",
         magenta="#ee7fac", green="#008a17", violet="#6a4ce2", red="#ec4647",
         gray="#8c8c8c", ink="#191919", light="#d9d9d9")
MM = 1 / 25.4


def panel(ax, letter):
    ax.text(-0.18, 1.06, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")


def save(fig, name):
    fig.savefig(F / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(F / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 1
def fig1():
    fig, ax = plt.subplots(figsize=(180 * MM, 90 * MM))
    ax.set_xlim(0, 180), ax.set_ylim(0, 82), ax.axis("off")

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc=fc, ec=C["ink"], lw=0.6))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontweight="bold", fontsize=7.4)
        ax.text(x + w / 2, y + h - 7.6, body, ha="center", va="top", fontsize=6.5, linespacing=1.3)

    def arrow(x0, y0, x1, y1, label=None):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=C["ink"], mutation_scale=7))
        if label:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.5, label, ha="center", fontsize=5.2, color="#444")

    box(2, 48, 32, 25, "Deed intake", "deed, parties, parcel\nbiometric & document\nchecks, encumbrance\ncertificate, approvals", "#eef4fc")
    box(40, 48, 34, 25, "Leak-free features", "28 features in 8 groups\nvelocity & holding period\ntransfer-graph cycles\nregistry consistency", "#eef4fc")
    box(80, 46, 46, 27, "TMIC-X risk model", "S1 boosted trees\nS2 random forest\nU1 isolation forest\nU2 autoencoder\n\u2192 meta-learner (stack + calibrate)", "#e6f6f1")
    box(132, 48, 46, 25, "Conformal triage", "auto-clear: P(fraud cleared) \u2264 \u03b1\nblock: P(legit blocked) \u2264 \u03b2\notherwise human review\n+ group-Shapley explanation", "#e6f6f1")
    box(2, 4, 56, 25, "k-of-n authority endorsement", "Sub-Registrar \u00b7 Land Resources\nIncome-Tax \u00b7 Registrar\nEd25519 signatures over the\nrecord digest", "#fdf1e9")
    box(64, 4, 56, 25, "LandLedger state machine", "atomic ownership mutation\n(no revenue-record lag)\nreplay guard \u00b7 AI-block gate\nsalted commitments, no PII", "#fdf1e9")
    box(126, 4, 52, 25, "Blocks & audit", "Merkle root per block\nhash-linked, proposer-signed\nreplica head cross-check\nO(log n) inclusion proofs", "#fdf1e9")
    arrow(34.8, 61, 39.2, 61)
    arrow(74.8, 61, 79.2, 61)
    arrow(126.8, 61, 131.2, 61)
    arrow(155, 47.2, 100, 30.2)
    ax.text(160, 39, "tier, score, model hash,\nexplanation hash on-chain", fontsize=5.3, color="#444", ha="left", va="center")
    arrow(18, 47.2, 18, 30.2)
    ax.text(20, 39, "endorse", fontsize=5.3, color="#444", va="center")
    ax.text(2, 78.5, "Intelligence layer", ha="left", fontsize=7, color="#1d5fae", fontweight="bold")
    ax.text(70, 39, "Verifiability layer", ha="center", fontsize=7, color="#b4521d", fontweight="bold")
    save(fig, "fig1_architecture")


# ------------------------------------------------------------------ Fig. 2
ORDER = ["Logistic regression", "TMIC v1 (single tree)", "Isolation forest (unsup.)",
         "Autoencoder (unsup.)", "Random forest", "Gradient-boosted trees", "TMIC-X (proposed)"]


def fig2():
    m = pd.read_csv(R / "metrics.csv")
    s = np.load(R / "scores_seed0.npz")
    y = s["y_test"]
    fig, axs = plt.subplots(2, 2, figsize=(180 * MM, 118 * MM), gridspec_kw=dict(wspace=0.55, hspace=0.45))
    axs = axs.ravel()
    ax = axs[0]
    for key, lab, col in [("p_tmicx", "TMIC-X", C["blue"]), ("p_hgb", "Gradient-boosted trees", C["aqua"]),
                          ("s_ae", "Autoencoder", C["orange"]), ("s_iso", "Isolation forest", C["gray"])]:
        p, r, _ = precision_recall_curve(y, s[key])
        ax.plot(r, p, color=col, lw=1.0, label=lab)
    ax.axhline(y.mean(), color=C["light"], lw=0.6, ls="--")
    ax.set_xlabel("Recall"), ax.set_ylabel("Precision"), ax.set_ylim(0, 1.02), ax.set_xlim(0, 1)
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.42), handlelength=1.2)
    panel(ax, "a")

    ax = axs[1]
    g = m[m.group == "model"].groupby("model").AUPRC.agg(["mean", "std"]).reindex(ORDER)
    yy = np.arange(len(g))
    cols = [C["blue"] if "TMIC-X" in i else C["gray"] for i in g.index]
    ax.barh(yy, g["mean"], xerr=g["std"], color=cols, height=0.6, error_kw=dict(lw=0.6, capsize=1.5))
    ax.set_yticks(yy, [i.replace(" (unsup.)", "*").replace(" (proposed)", "") for i in g.index])
    ax.set_xlabel("AUPRC (test 2023–24)"), ax.set_xlim(0, 1)
    panel(ax, "b")

    ax = axs[2]
    for key, lab, col in [("p_tmicx", "TMIC-X (calibrated)", C["blue"]),
                          ("p_hgb", "Boosted trees (class-weighted)", C["orange"])]:
        p = s[key]
        q = np.quantile(p, np.linspace(0, 1, 11))
        q[0], q[-1] = -1, 2
        idx = np.digitize(p, q[1:-1])
        xs = [p[idx == b].mean() for b in range(10)]
        ys = [y[idx == b].mean() for b in range(10)]
        xs, ys = np.array(xs), np.array(ys)
        ok = ys > 0                     # bins with no observed fraud cannot be drawn on a log scale
        ax.plot(xs[ok], ys[ok], marker="o", ms=2.5, lw=0.9, color=col, label=lab)
    ax.plot([1e-4, 1], [1e-4, 1], color=C["light"], lw=0.6, ls="--")
    ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlim(1e-4, 1), ax.set_ylim(1e-4, 1)
    ax.set_xlabel("Predicted fraud probability"), ax.set_ylabel("Observed fraud rate")
    ax.legend(loc="upper left", handlelength=1.2)
    panel(ax, "c")

    ax = axs[3]
    rt = pd.read_csv(R / "random_vs_temporal.csv").groupby(["model", "protocol"]).AUPRC.agg(["mean", "std"]).reset_index()
    models = ["TMIC v1 (single tree)", "Gradient-boosted trees"]
    w = 0.36
    for j, (prot, col) in enumerate([("random 80/20 split", C["light"]), ("temporal split", C["blue"])]):
        d = rt[rt.protocol == prot].set_index("model").reindex(models)
        ax.bar(np.arange(2) + (j - 0.5) * w, d["mean"], w * 0.92, yerr=d["std"], color=col,
               label=prot, error_kw=dict(lw=0.6, capsize=1.5), edgecolor=C["ink"] if j == 0 else col, lw=0.3)
    ax.set_xticks(np.arange(2), ["Single tree\n(TMIC v1)", "Boosted\ntrees"])
    ax.set_ylabel("AUPRC"), ax.set_ylim(0, 1.15)
    ax.legend(loc="upper left", handlelength=1, ncol=1)
    panel(ax, "d")
    save(fig, "fig2_performance")


# ------------------------------------------------------------------ Fig. 3
TYP = ["double_sale", "impersonation", "forged_poa", "circular_flip", "undervaluation",
       "encumbrance_conceal", "synthetic_identity"]
TYPL = ["Double sale", "Impersonation", "Forged PoA", "Circular flip", "Undervaluation",
        "Encumbrance\nconcealment", "Synthetic identity\n(emergent)"]


def fig3():
    t = pd.read_csv(R / "typology_recall.csv")
    lo = pd.read_csv(R / "loto.csv")
    dr = pd.read_csv(R / "drift.csv")
    fig = plt.figure(figsize=(180 * MM, 118 * MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], wspace=0.45, hspace=0.95)
    ax = fig.add_subplot(gs[0, 0])
    mods = ["TMIC v1 (single tree)", "Autoencoder (unsup.)", "Random forest", "Gradient-boosted trees", "TMIC-X (proposed)"]
    P = t[t.model.isin(mods)].pivot_table(index="model", columns="typology", values="recall").reindex(index=mods, columns=TYP)
    im = ax.imshow(P.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            v = P.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.3, color="white" if v > 0.6 else C["ink"])
    ax.set_xticks(range(len(TYP)), [l.replace("\n", " ") for l in TYPL], rotation=40, ha="right")
    ax.set_yticks(range(len(mods)), ["TMIC v1", "Autoencoder", "Random forest", "Boosted trees", "TMIC-X"])
    ax.spines[:].set_visible(False)
    ax.set_title("Recall at a 5% alert budget", fontsize=6.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=5), cb.outline.set_linewidth(0.4)
    panel(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    held = TYP[:6]
    g = lo.groupby(["held_out", "model"]).recall.agg(["mean", "std"]).reset_index()
    w = 0.26
    for j, (mn, col, lab) in enumerate([("Gradient-boosted trees", C["aqua"], "Boosted trees"),
                                        ("Autoencoder (unsup.)", C["orange"], "Autoencoder"),
                                        ("TMIC-X (proposed)", C["blue"], "TMIC-X")]):
        d = g[g.model == mn].set_index("held_out").reindex(held)
        ax.bar(np.arange(6) + (j - 1) * w, d["mean"], w * 0.9, yerr=d["std"], color=col, label=lab,
               error_kw=dict(lw=0.5, capsize=1))
    ax.set_xticks(range(6), [l.replace("\n", " ") for l in TYPL[:6]], rotation=40, ha="right")
    ax.set_ylabel("Recall on unseen typology"), ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", handlelength=1)
    panel(ax, "b")

    ax = fig.add_subplot(gs[1, 0])
    d = dr.groupby("period")[["TMICX", "HGB"]].agg(["mean", "std"])
    x = np.arange(len(d))
    for key, col, lab in [("TMICX", C["blue"], "TMIC-X"), ("HGB", C["aqua"], "Boosted trees")]:
        ax.errorbar(x, d[(key, "mean")], yerr=d[(key, "std")], color=col, lw=1, marker="o", ms=2.5,
                    capsize=1.2, elinewidth=0.5, label=lab)
    ax.axvline(1.5, color=C["light"], lw=0.6, ls="--")
    ax.text(1.6, 0.93, "emergent typology\nappears", fontsize=5.2, color="#555")
    ax.set_xticks(x, d.index, rotation=40, ha="right")
    ax.set_ylabel("AUPRC"), ax.set_ylim(0.4, 1)
    ax.legend(loc="lower left", handlelength=1.2)
    panel(ax, "c")

    ax = fig.add_subplot(gs[1, 1])
    nv = pd.read_csv(R / "novelty_reserve.csv")
    per_seed = nv[nv.metric == "recall_unseen"].groupby(["seed", "reserve"]).value.mean().unstack()
    kn = nv[nv.metric == "recall_known"].groupby(["seed", "reserve"]).value.mean().unstack()
    em = nv[nv.metric == "recall_emergent"].groupby(["seed", "reserve"]).value.mean().unstack()
    r = per_seed.columns.values
    ax.errorbar(r, per_seed.mean(), yerr=per_seed.std(), color=C["blue"], marker="o", ms=2.5, lw=1,
                capsize=1.2, elinewidth=0.5, label="Unseen typologies (held out)")
    ax.errorbar(r, kn.mean(), yerr=kn.std(), color=C["gray"], marker="s", ms=2.5, lw=1,
                capsize=1.2, elinewidth=0.5, label="Known typologies")
    ax.errorbar(r, em.mean(), yerr=em.std(), color=C["orange"], marker="^", ms=2.5, lw=1,
                capsize=1.2, elinewidth=0.5, label="Synthetic identity (emergent)")
    ax.set_xlabel("Share of 5% alert budget reserved for autoencoder")
    ax.set_ylabel("Recall"), ax.set_ylim(0, 1.0), ax.set_xticks(r)
    ax.legend(loc="center right", handlelength=1.2, bbox_to_anchor=(1, 0.42))
    panel(ax, "d")
    save(fig, "fig3_generalisation")


# ------------------------------------------------------------------ Fig. 4
def fig4():
    cf = pd.read_csv(R / "conformal.csv")
    g = cf.groupby(["setting", "alpha"]).agg(["mean", "std"]).reset_index()
    sets = [("exchangeable control (random halves of 2023-24)", C["gray"], "Exchangeable control"),
            ("temporal (calibrate 2022, test 2023-24)", C["orange"], "Static calibration (2022)"),
            ("rolling recalibration (12-month window, 90-day label delay)", C["blue"], "Rolling recalibration")]
    fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 50 * MM), gridspec_kw=dict(wspace=0.45))
    for ax, col_, ylab, letter in [(axs[0], "fraud_auto_cleared", "Frauds auto-cleared (realised)", "a"),
                                   (axs[1], "review_fraction", "Deeds sent to human review", "b"),
                                   (axs[2], "fraud_caught_blocked", "Frauds auto-blocked", "c")]:
        for st, col, lab in sets:
            d = g[g.setting == st]
            ax.errorbar(d.alpha, d[(col_, "mean")], yerr=d[(col_, "std")], color=col, marker="o", ms=2.5,
                        lw=1, capsize=1.2, elinewidth=0.5, label=lab)
        if col_ == "fraud_auto_cleared":
            ax.plot([0, 0.21], [0, 0.21], color=C["ink"], lw=0.6, ls="--")
            ax.text(0.13, 0.095, "target α", fontsize=5.5, rotation=0)
        ax.set_xlabel("Target α (frauds auto-cleared)"), ax.set_ylabel(ylab)
        ax.set_ylim(0, None if col_ != "fraud_caught_blocked" else 1)
        panel(ax, letter)
    axs[0].legend(loc="upper left", handlelength=1.2)
    save(fig, "fig4_conformal")


# ------------------------------------------------------------------ Fig. 5
def fig5():
    sh = pd.read_csv(R / "shapley_groups.csv")
    groups = [c for c in sh.columns if c not in ("base", "logit", "typology", "p")]
    order = ["legitimate"] + TYP
    M = sh.groupby("typology")[groups].mean().reindex(order)
    fig = plt.figure(figsize=(180 * MM, 62 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1, 1], wspace=1.05)
    ax = fig.add_subplot(gs[0])
    lim = np.nanmax(np.abs(M.values))
    im = ax.imshow(M.values.T, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(i, j, f"{v:+.1f}", ha="center", va="center", fontsize=5, color="white" if abs(v) > 0.6 * lim else C["ink"])
    ax.set_xticks(range(len(order)), ["Legitimate"] + [l.replace("\n", " ") for l in TYPL], rotation=40, ha="right")
    ax.set_yticks(range(len(groups)), groups)
    ax.spines[:].set_visible(False)
    ax.set_title("Mean Shapley contribution (log-odds)", fontsize=6.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=5), cb.outline.set_linewidth(0.4)
    panel(ax, "a")
    for k, (typ, letter) in enumerate([("circular_flip", "b"), ("forged_poa", "c")]):
        ax = fig.add_subplot(gs[k + 1])
        cand = sh[sh.typology == typ].sort_values("p")
        row = cand.iloc[len(cand) // 2]
        vals = row[groups].values.astype(float)
        o = np.argsort(np.abs(vals))[::-1]
        cum = row["base"]
        for i, gi in enumerate(o):
            v = vals[gi]
            ax.barh(i, v, left=cum, color=C["red"] if v > 0 else C["blue"], height=0.6)
            cum += v
        ax.axvline(row["base"], color=C["gray"], lw=0.5, ls=":")
        ax.axvline(row["logit"], color=C["ink"], lw=0.6)
        ax.set_yticks(range(len(o)), [groups[g] for g in o])
        ax.invert_yaxis()
        ax.set_xlabel("Log-odds of fraud")
        nice = TYPL[TYP.index(typ)].replace("\n", " ")
        ax.set_title(f"{nice} deed, p = {row['p']:.2f}", fontsize=6.5)
        panel(ax, letter)
    save(fig, "fig5_explanations")


# ------------------------------------------------------------------ Fig. 6
def fig6():
    tp = pd.read_csv(R / "ledger_throughput.csv")
    mk = pd.read_csv(R / "ledger_merkle.csv")
    co = pd.read_csv(R / "ledger_collusion.csv")
    fig, axs = plt.subplots(1, 4, figsize=(180 * MM, 46 * MM), gridspec_kw=dict(wspace=0.6))
    ax = axs[0]
    for k, col in [(1, C["gray"]), (3, C["blue"]), (4, C["orange"])]:
        d = tp[tp.endorsements_k == k]
        ax.plot(d.block_size, d.commit_tps, marker="o", ms=2.5, lw=1, color=col, label=f"k = {k}")
    ax.set_xscale("log", base=2), ax.set_xlabel("Records per block"), ax.set_ylabel("Commit throughput (records s$^{-1}$)")
    ax.set_ylim(0, None), ax.legend(loc="center right", handlelength=1.2)
    panel(ax, "a")
    ax = axs[1]
    ax.plot(mk.records, mk.proof_bytes, marker="o", ms=2.5, lw=1, color=C["blue"])
    ax.set_xscale("log"), ax.set_xlabel("Records in tree"), ax.set_ylabel("Inclusion-proof size (bytes)")
    ax.set_ylim(0, None)
    panel(ax, "b")
    ax = axs[2]
    ax.plot(mk.records, mk.verify_us, marker="o", ms=2.5, lw=1, color=C["aqua"])
    ax.set_xscale("log"), ax.set_xlabel("Records in tree"), ax.set_ylabel("Proof verification time (µs)")
    ax.set_ylim(0, None)
    panel(ax, "c")
    ax = axs[3]
    d4 = co[co.n == 4]
    for p, col in [(0.05, C["blue"]), (0.10, C["orange"]), (0.20, C["red"])]:
        d = d4[d4.p_compromise == p]
        ax.plot(d.k, d.analytic, marker="o", ms=2.5, lw=1, color=col, label=f"p = {p:.2f}")
    ax.plot(d4.k.unique(), 0.5 ** d4.k.unique(), color=C["gray"], lw=0.8, ls="--", label="(1/2)$^N$ bound of prior work")
    ax.set_yscale("log"), ax.set_xticks([1, 2, 3, 4]), ax.set_xlabel("Endorsements required, k (of n = 4)")
    ax.set_ylabel("P(fraudulent record endorsed)")
    ax.legend(loc="lower left", handlelength=1.2)
    panel(ax, "d")
    save(fig, "fig6_ledger")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["1", "2", "3", "4", "5", "6"]
    for w in which:
        globals()[f"fig{w}"]()
        print("fig", w)
