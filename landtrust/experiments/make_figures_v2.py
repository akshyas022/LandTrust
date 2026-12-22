"""Additional and re-organised figures for the full-length article.
Usage: python -m experiments.make_figures_v2
Produces figures/F01..F12 (methods: F01-F04, results: F05-F12)."""
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Circle

from experiments import make_figures as mf
from experiments.make_figures import C, MM, R, F, TYP, TYPL, ORDER, panel, save

plt.rcParams.update(mf.plt.rcParams)


def box(ax, x, y, w, h, title, body="", fc="#ffffff", fs=6.2, tfs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc=fc, ec=C["ink"], lw=0.6))
    if body:
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontweight="bold", fontsize=tfs)
        ax.text(x + w / 2, y + h - 6.4, body, ha="center", va="top", fontsize=fs, linespacing=1.3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontweight="bold", fontsize=tfs)


def arrow(ax, x0, y0, x1, y1, label=None, color=None, ls="-", lfs=5.4, off=1.3):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=color or C["ink"], mutation_scale=7, ls=ls))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + off, label, ha="center", fontsize=lfs, color="#444")


# ------------------------------------------------------------- F02 TMIC-X layers
def f02_tmicx_layers():
    s = np.load(R / "scores_seed0.npz")
    w = s["meta_coef"]
    b = float(s["meta_int"][0])
    fig, ax = plt.subplots(figsize=(180 * MM, 112 * MM))
    ax.set_xlim(0, 180), ax.set_ylim(0, 112), ax.axis("off")
    # input layer: 8 feature groups
    groups = ["Identity (3)", "Authority (3)", "Valuation (4)", "Velocity (5)", "Network (2)",
              "Encumbrance (4)", "Registry (3)", "Context (4)"]
    ax.text(14, 108, "Input layer\n28 features, 8 groups", ha="center", va="top", fontsize=6.6, fontweight="bold")
    for i, g in enumerate(groups):
        y = 92 - i * 10.5
        ax.add_patch(FancyBboxPatch((2, y), 24, 7.5, boxstyle="round,pad=0.2,rounding_size=1", fc="#eef4fc", ec=C["blue"], lw=0.5))
        ax.text(14, y + 3.75, g, ha="center", va="center", fontsize=5.8)
    # channels
    ax.text(70, 108, "Channel layer (4 base learners)", ha="center", va="top", fontsize=6.6, fontweight="bold")
    box(ax, 36, 82, 44, 18, "S1  Gradient-boosted trees", "≤400 rounds (early stop), 31 leaves\nclass-balanced, L2 = 1, lr = 0.05\noutput: logit z$_1$", fc="#e6f6f1", fs=5.6)
    box(ax, 36, 60, 44, 18, "S2  Random forest", "300 trees, √28 features/split\nmin. 2 samples per leaf\noutput: logit z$_2$", fc="#e6f6f1", fs=5.6)
    box(ax, 36, 38, 44, 18, "U1  Isolation forest", "300 trees, 2,048 samples/tree\nfitted on legitimate deeds only\noutput: anomaly score z$_3$", fc="#fdf1e9", fs=5.6)
    # autoencoder lattice
    ax.add_patch(FancyBboxPatch((36, 3), 44, 31, boxstyle="round,pad=0.3,rounding_size=1.2", fc="#fdf1e9", ec=C["ink"], lw=0.6))
    ax.text(58, 32.6, "U2  Dense autoencoder", ha="center", va="top", fontsize=6.6, fontweight="bold")
    sizes = [28, 24, 8, 24, 28]
    shown = [8, 7, 4, 7, 8]
    xs = np.linspace(41, 75, 5)
    pos = []
    for xi, n, sh in zip(xs, sizes, shown):
        ys = np.linspace(11, 28, sh) if sh > 1 else [18]
        pos.append([(xi, yy) for yy in ys])
    for l in range(4):
        for (x0, y0) in pos[l]:
            for (x1, y1) in pos[l + 1]:
                ax.plot([x0, x1], [y0, y1], color="#c9c9c9", lw=0.15, zorder=1)
    for l, (xi, n) in enumerate(zip(xs, sizes)):
        for (x0, y0) in pos[l]:
            ax.add_patch(Circle((x0, y0), 0.75, fc=C["orange"] if l == 2 else "#ffffff", ec=C["ink"], lw=0.35, zorder=2))
        ax.text(xi, 7.3, f"{n}", ha="center", fontsize=5.3)
    ax.text(58, 4.4, "ReLU layers; output z$_4$ = log reconstruction MSE", ha="center", fontsize=4.6, color="#444")
    for i in range(8):
        y = 92 - i * 10.5 + 3.75
        for ty in (91, 69, 47, 18):
            ax.plot([26.5, 35.5], [y, ty], color=C["light"], lw=0.25, zorder=0)
    # meta layer
    ax.text(116, 108, "Fusion layer", ha="center", va="top", fontsize=6.6, fontweight="bold")
    box(ax, 92, 46, 48, 44, "Meta-learner (fitted on 2021)",
        "standardise: ẑ$_j$ = (z$_j$ − μ$_j$)/σ$_j$\n\n"
        f"s = {b:.2f} + {w[0]:.2f}·ẑ$_1$ + {w[1]:.2f}·ẑ$_2$\n      {w[2]:+.2f}·ẑ$_3$ {w[3]:+.2f}·ẑ$_4$\n\n"
        "p = 1/(1 + e$^{-s}$)  (Platt calibration)\n\nfitted weights (seed 0): supervised\nchannels dominate; anomaly channels\nreceive near-zero weight",
        fc="#f4f0fd", fs=5.9)
    for ty in (91, 69, 47, 18):
        arrow(ax, 80.8, ty, 91.2, 68)
    box(ax, 92, 8, 48, 32, "Novelty reserve (optional)",
        "flag top (1−r)·B deeds by p\nthen fill remaining r·B of the\nalert budget B = 5% with the\nhighest autoencoder scores\n(label-free; r = 0.1 recommended)", fc="#fff8e6", fs=5.9)
    arrow(ax, 116, 45.2, 116, 40.8)
    # decision layer
    ax.text(162, 108, "Decision layer", ha="center", va="top", fontsize=6.6, fontweight="bold")
    box(ax, 146, 72, 32, 18, "Block", "s > t$_{high}$\nP(legit blocked) ≤ β", fc="#fde8e8", fs=5.8)
    box(ax, 146, 50, 32, 18, "Human review", "t$_{low}$ ≤ s ≤ t$_{high}$", fc="#fff8e6", fs=5.8)
    box(ax, 146, 28, 32, 18, "Auto-clear", "s < t$_{low}$\nP(fraud cleared) ≤ α", fc="#e6f6f1", fs=5.8)
    box(ax, 146, 4, 32, 20, "Group-Shapley", "8 groups, 2$^8$ coalitions\nexplanation hash → ledger", fc="#eef4fc", fs=5.8)
    for ty in (81, 59, 37):
        arrow(ax, 140.8, 68, 145.2, ty)
    arrow(ax, 140.8, 60, 145.2, 14, ls="--")
    save(fig, "F02_tmicx_layers")


# ----------------------------------------------------------- F03 LandLedger detail
def f03_ledger_detail():
    fig, ax = plt.subplots(figsize=(180 * MM, 118 * MM))
    ax.set_xlim(0, 180), ax.set_ylim(0, 118), ax.axis("off")
    ax.text(2, 115, "a", fontsize=8, fontweight="bold", va="top")
    ax.text(8, 115, "Record, block and chain structure", fontsize=6.8, fontweight="bold", va="top")
    # record schema
    fields = ["tx_id", "parcel", "seller = H(salt‖id)", "buyer = H(salt‖id)", "deed = H(document)",
              "tier ∈ {clear, review, block}", "score (calibrated p)", "model = H(artefact)", "expl = H(Shapley)", "ts"]
    ax.add_patch(FancyBboxPatch((3, 52), 45, 56, boxstyle="round,pad=0.3,rounding_size=1", fc="#eef4fc", ec=C["ink"], lw=0.6))
    ax.text(25.5, 106, "Record r", ha="center", va="top", fontsize=6.4, fontweight="bold")
    for i, f in enumerate(fields):
        ax.text(5.5, 101 - i * 4.4, f, fontsize=4.9, va="top", family="DejaVu Sans Mono")
    ax.text(5.5, 58.5, "+ endorsements:\n {authority: Ed25519\n  sig over H(r)}", fontsize=4.6, va="top", color="#444")
    # merkle tree
    ax.text(87, 108, "Merkle tree of block k (8 records)", ha="center", va="top", fontsize=6.4, fontweight="bold")
    lv = [8, 4, 2, 1]
    ycoords = [60, 73, 86, 99]
    pts = []
    for l, (n, yv) in enumerate(zip(lv, ycoords)):
        xs = np.linspace(56, 118, n) if n > 1 else [87]
        pts.append(list(xs))
    proof = {0: 2, 1: 0, 2: 1}  # sibling indices for leaf 3
    path = {0: 3, 1: 1, 2: 0, 3: 0}
    for l in range(3):
        for i, xv in enumerate(pts[l]):
            ax.plot([xv, pts[l + 1][i // 2]], [ycoords[l] + 1.6, ycoords[l + 1] - 1.6], color="#999", lw=0.5)
    for l, (n, yv) in enumerate(zip(lv, ycoords)):
        for i, xv in enumerate(pts[l]):
            fc = "#ffffff"
            if path.get(l) == i:
                fc = C["blue"]
            elif l < 3 and proof.get(l) == i:
                fc = C["orange"]
            ax.add_patch(FancyBboxPatch((xv - 3, yv - 1.6), 6, 3.2, boxstyle="round,pad=0.1", fc=fc, ec=C["ink"], lw=0.4))
            lab = f"r{i}" if l == 0 else ("root" if l == 3 else "h")
            ax.text(xv, yv, lab, ha="center", va="center", fontsize=5, color="white" if fc == C["blue"] else C["ink"])
    ax.text(87, 54.5, "leaf = H(0x00‖H(r)), node = H(0x01‖left‖right)\nblue: path of r3; orange: inclusion proof (log$_2$8 = 3 hashes)",
            ha="center", va="top", fontsize=5.2, color="#444")
    # block header & chain
    for j, xb in enumerate([124, 152]):
        ax.add_patch(FancyBboxPatch((xb, 56), 25, 50, boxstyle="round,pad=0.3,rounding_size=1", fc="#fdf1e9", ec=C["ink"], lw=0.6))
        ax.text(xb + 12.5, 104, f"Block {'k' if j == 0 else 'k+1'}", ha="center", va="top", fontsize=6.2, fontweight="bold")
        for i, f in enumerate(["height", "prev = H(hdr$_{k-1}$)" if j == 0 else "prev = H(hdr$_k$)", "root", "n records",
                               "timestamp", "hash = H(hdr)", "proposer sig", "records[ ]"]):
            ax.text(xb + 2, 97 - i * 5, f, fontsize=5.2, va="top")
    arrow(ax, 149.6, 91.5, 152.4, 91.5)
    arrow(ax, 116.5, 99, 123.5, 86.5)
    arrow(ax, 48.8, 70, 54, 62)
    # admission state machine
    ax.text(2, 47, "b", fontsize=8, fontweight="bold", va="top")
    ax.text(8, 47, "Admission state machine (all checks must pass; ownership changes atomically)", fontsize=6.8, fontweight="bold", va="top")
    steps = [("Submit r +\nendorse-\nments", "#ffffff"), ("tx_id unseen?", "#eef4fc"), ("≥ k valid Ed25519\nsignatures?", "#eef4fc"),
             ("tier ≠ block or\nregistrar override?", "#eef4fc"), ("seller ==\nowner[parcel]?", "#eef4fc"), ("owner ← buyer\n(atomic);\nappend", "#e6f6f1"),
             ("Seal block:\nMerkle root, sign", "#e6f6f1")]
    xs = np.linspace(3, 155, len(steps))
    for i, (t, fc) in enumerate(steps):
        ax.add_patch(FancyBboxPatch((xs[i], 26), 20, 13, boxstyle="round,pad=0.3,rounding_size=1", fc=fc, ec=C["ink"], lw=0.6))
        ax.text(xs[i] + 10, 32.5, t, ha="center", va="center", fontsize=5.0)
        if i < len(steps) - 1:
            arrow(ax, xs[i] + 20.6, 32.5, xs[i + 1] - 0.6, 32.5)
    rej = ["replay", "insufficient_endorsements", "ai_block", "seller_not_owner"]
    for i, rname in enumerate(rej):
        x0 = xs[i + 1] + 10
        arrow(ax, x0, 25.4, x0, 15.5, color=C["red"])
        ax.add_patch(FancyBboxPatch((x0 - 10, 7), 20, 8, boxstyle="round,pad=0.2,rounding_size=1", fc="#fde8e8", ec=C["red"], lw=0.5))
        ax.text(x0, 11, "reject:\n" + rname.replace("_", " ").replace("insufficient ", "too few\n"), ha="center", va="center", fontsize=4.8)
    ax.text(179, 11, "Audit: recompute links, roots,\nheader hashes, all signatures,\ntx uniqueness; compare\nreplica heads", ha="right", va="center", fontsize=4.9, color="#444")
    ax.text(8, 42.5, "pass → next check (left to right); fail → reject (red)", fontsize=5.2, color="#444")
    save(fig, "F03_ledger_detail")


# ----------------------------------------------------------- F04 protocol timeline
def f04_protocol():
    fig, axs = plt.subplots(1, 2, figsize=(180 * MM, 52 * MM), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.35))
    ax = axs[0]
    spans = [("Training (TMIC-X base channels)", 2015, 2021, C["blue"]), ("Validation / meta-learner", 2021, 2022, C["violet"]),
             ("Conformal calibration", 2022, 2023, C["orange"]), ("Test", 2023, 2025, C["red"])]
    for i, (lab, a, b, col) in enumerate(spans):
        ax.barh(3 - i, b - a, left=a, color=col, height=0.55)
        ax.text(a + 0.05, 3 - i + 0.42, lab, fontsize=5.8, va="bottom")
    ax.barh(-1, 1, left=2021.75, color=C["gray"], height=0.35)
    ax.annotate("", xy=(2023.05, -1), xytext=(2022.75, -1), arrowprops=dict(arrowstyle="-|>", lw=0.6))
    ax.text(2015.05, -1, "Rolling recalibration (one test month):\n12 months of labels, 90-day delay", fontsize=5.4, va="center")
    ax.axvline(2023, color=C["ink"], lw=0.6, ls="--")
    ax.text(2023.1, -1.75, "emergent synthetic-identity\ntypology appears", fontsize=5.3, va="top")
    ax.set_xlim(2015, 2025), ax.set_ylim(-2.6, 4.2)
    ax.set_yticks([]), ax.set_xticks(range(2015, 2026))
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Year")
    panel(ax, "a")
    ax = axs[1]
    yrs = np.arange(2015, 2025)
    m = 0.15 + 0.40 * (yrs - 2015) / 9
    a_, b_ = 2 + 6 * m, 2 + 6 * (1 - m)
    sd = np.sqrt(a_ * b_ / ((a_ + b_) ** 2 * (a_ + b_ + 1)))
    mean = a_ / (a_ + b_)
    ax.step(yrs, mean, where="mid", color=C["blue"], lw=1.2, label="mean of s (Beta draw)")
    ax.fill_between(yrs, mean - sd, mean + sd, step="mid", color=C["blue"], alpha=0.15, lw=0, label="\u00b11 s.d.")
    ax.set_xlabel("Year"), ax.set_ylabel("Fraud sophistication s"), ax.set_ylim(0, 1)
    ax.text(2015.3, 0.88, "x = (1 − s)·x$_{fraud}$ + s·x$_{legit}$", fontsize=6)
    ax.legend(loc="lower right")
    panel(ax, "b")
    save(fig, "F04_protocol")


# -------------------------------------------------------------- F05 dataset
def f05_dataset():
    df = pd.read_csv(R / "simulated_registry_seed0.csv.gz")
    fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 56 * MM), gridspec_kw=dict(wspace=0.5))
    ax = axs[0]
    fr = df[df.typology > 0]
    ct = fr.groupby(["year", "typology"]).size().unstack(fill_value=0)
    cols = [C["blue"], C["orange"], C["aqua"], C["yellow"], C["magenta"], C["green"], C["violet"]]
    bottom = np.zeros(len(ct))
    for j, k in enumerate(range(1, 8)):
        v = ct.get(k, pd.Series(0, index=ct.index)).values
        ax.bar(ct.index, v, bottom=bottom, color=cols[j], width=0.75, label=TYPL[k - 1].replace("\n", " "), edgecolor="white", lw=0.3)
        bottom += v
    ax.set_xlabel("Year"), ax.set_ylabel("Fraudulent deeds")
    ax.set_xticks(ct.index, [str(y)[2:] for y in ct.index])
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2, fontsize=5.2, handlelength=1)
    panel(ax, "a")
    ax = axs[1]
    for k, col, lab in [(0, C["gray"], "Legitimate sales"), (5, C["magenta"], "Undervaluation")]:
        d = df[(df.typology == k) & (df.deed_sale == 1)]
        g = d.groupby("year").consideration_ratio
        ax.errorbar(g.median().index, g.median().values,
                    yerr=[g.median() - g.quantile(0.25), g.quantile(0.75) - g.median()],
                    color=col, marker="o", ms=2.5, lw=1, capsize=1.2, elinewidth=0.5, label=lab)
    ax.set_xlabel("Year"), ax.set_ylabel("Consideration / guideline value\n(median, IQR)")
    ax.legend(loc="lower right")
    panel(ax, "b")
    ax = axs[2]
    feats = ["biometric_score", "doc_score", "buyer_id_age_days", "poa_used", "cycle_3hop", "mutation_pending", "seller_prior_deed_same_parcel", "ec_crosscheck_mismatch"]
    labs = ["Biometric score", "Document score", "Buyer ID age", "PoA used", "Transfer cycle", "Mutation pending", "Same seller, same parcel", "EC mismatch"]
    M = df.groupby("typology")[feats].mean()
    Z = (M - M.loc[0]) / (df[feats].std() + 1e-9)
    im = ax.imshow(Z.loc[1:7].T.values, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
    ax.set_yticks(range(len(feats)), labs)
    ax.set_xticks(range(7), [l.split("\n")[0] for l in TYPL], rotation=45, ha="right")
    ax.spines[:].set_visible(False)
    ax.set_title("Standardised difference from legitimate", fontsize=6.2)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.ax.tick_params(labelsize=5), cb.outline.set_linewidth(0.4)
    panel(ax, "c")
    save(fig, "F05_dataset")


# ---------------------------------------------------- F07 typologies + ablation + drift
def f07_typology_ablation():
    m = pd.read_csv(R / "metrics.csv")
    t = pd.read_csv(R / "typology_recall.csv")
    dr = pd.read_csv(R / "drift.csv")
    fig = plt.figure(figsize=(180 * MM, 112 * MM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], wspace=0.5, hspace=0.9)
    ax = fig.add_subplot(gs[0, :])
    mods = ["TMIC v1 (single tree)", "Autoencoder (unsup.)", "Random forest", "Gradient-boosted trees", "TMIC-X (proposed)"]
    P = t[t.model.isin(mods)].pivot_table(index="model", columns="typology", values="recall").reindex(index=mods, columns=TYP)
    im = ax.imshow(P.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            v = P.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.6, color="white" if v > 0.6 else C["ink"])
    ax.set_xticks(range(len(TYP)), [l.replace("\n", " ") for l in TYPL], rotation=20, ha="right")
    ax.set_yticks(range(len(mods)), ["TMIC v1", "Autoencoder", "Random forest", "Boosted trees", "TMIC-X"])
    ax.spines[:].set_visible(False)
    ax.set_title("Recall by fraud typology at a 5% alert budget (mean of five seeds)", fontsize=6.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cb.ax.tick_params(labelsize=5), cb.outline.set_linewidth(0.4)
    panel(ax, "a")
    ax = fig.add_subplot(gs[1, 0])
    abl = ["TMIC-X (proposed)", "TMIC-X without unsupervised channels", "TMIC-X without meta-calibration",
           "TMIC-X without graph features", "TMIC-X without registry-consistency features", "TMIC-X without supervised channels"]
    labs = ["Full TMIC-X", "− unsupervised channels", "− meta-calibration", "− network features",
            "− registry consistency", "− supervised channels"]
    g = m.groupby("model").AUPRC.agg(["mean", "std"]).reindex(abl)
    yy = np.arange(len(abl))
    ax.barh(yy, g["mean"], xerr=g["std"], color=[C["blue"]] + [C["gray"]] * 5, height=0.6, error_kw=dict(lw=0.6, capsize=1.5))
    ax.set_yticks(yy, labs), ax.invert_yaxis()
    ax.set_xlabel("AUPRC (test 2023–24)"), ax.set_xlim(0, 0.85)
    for i, (v, e) in enumerate(zip(g["mean"], g["std"])):
        ax.text(v + e + 0.015, i, f"{v:.3f}", va="center", fontsize=5.4)
    panel(ax, "b")
    ax = fig.add_subplot(gs[1, 1])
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
    save(fig, "F07_typology_ablation_drift")


# ------------------------------------------------------- F08 unseen + novelty
def f08_unseen():
    lo = pd.read_csv(R / "loto.csv")
    nv = pd.read_csv(R / "novelty_reserve.csv")
    fig, axs = plt.subplots(1, 2, figsize=(180 * MM, 60 * MM), gridspec_kw=dict(wspace=0.35))
    ax = axs[0]
    held = TYP[:6]
    g = lo.groupby(["held_out", "model"]).recall.agg(["mean", "std"]).reset_index()
    w = 0.26
    for j, (mn, col, lab) in enumerate([("Gradient-boosted trees", C["aqua"], "Boosted trees"),
                                        ("Autoencoder (unsup.)", C["orange"], "Autoencoder"),
                                        ("TMIC-X (proposed)", C["blue"], "TMIC-X")]):
        d = g[g.model == mn].set_index("held_out").reindex(held)
        ax.bar(np.arange(6) + (j - 1) * w, d["mean"], w * 0.9, yerr=d["std"], color=col, label=lab,
               error_kw=dict(lw=0.5, capsize=1))
    ax.set_xticks(range(6), [l.replace("\n", " ") for l in TYPL[:6]], rotation=30, ha="right")
    ax.set_ylabel("Recall on withheld typology"), ax.set_ylim(0, 1.08)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1)
    panel(ax, "a")
    ax = axs[1]
    per = nv[nv.metric == "recall_unseen"].groupby(["seed", "reserve"]).value.mean().unstack()
    kn = nv[nv.metric == "recall_known"].groupby(["seed", "reserve"]).value.mean().unstack()
    em = nv[nv.metric == "recall_emergent"].groupby(["seed", "reserve"]).value.mean().unstack()
    pr = nv[nv.metric == "precision"].groupby(["seed", "reserve"]).value.mean().unstack()
    r = per.columns.values
    for D, col, mk, lab in [(per, C["blue"], "o", "Withheld typologies"), (kn, C["gray"], "s", "Known typologies"),
                            (pr, C["green"], "D", "Precision (all alerts)"), (em, C["orange"], "^", "Synthetic identity (emergent)")]:
        ax.errorbar(r, D.mean(), yerr=D.std(), color=col, marker=mk, ms=2.5, lw=1, capsize=1.2, elinewidth=0.5, label=lab)
    ax.set_xlabel("Share r of the 5% alert budget reserved for the autoencoder")
    ax.set_ylabel("Recall / precision"), ax.set_ylim(0, 1.0), ax.set_xticks(r)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, handlelength=1.2)
    panel(ax, "b")
    save(fig, "F08_unseen_novelty")


# --------------------------------------------------- F11 ledger security
def f11_ledger_security():
    adm = pd.read_csv(R / "ledger_admission.csv")
    tam = pd.read_csv(R / "ledger_tamper.csv")
    co = pd.read_csv(R / "ledger_collusion.csv")
    fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 58 * MM), gridspec_kw=dict(wspace=0.95, width_ratios=[1, 1, 1]))
    ax = axs[0]
    names = {"legitimate": "Legitimate", "double_sale": "Double sale", "replay": "Replay", "two_endorsements_only": "2 of 3 endorsements",
             "forged_endorsements": "Forged keys", "ai_block_no_override": "AI block, no override", "ai_block_with_override": "AI block + override"}
    yy = np.arange(len(adm))
    cols = [C["green"] if s in ("legitimate", "ai_block_with_override") else C["red"] for s in adm.scenario]
    ax.barh(yy, adm.admitted_rate * 100, color=cols, height=0.6)
    ax.set_yticks(yy, [names[s] for s in adm.scenario]), ax.invert_yaxis()
    ax.set_xlabel("Submissions admitted (%)"), ax.set_xlim(0, 110)
    for i, v in enumerate(adm.admitted):
        ax.text(adm.admitted_rate.iloc[i] * 100 + 2, i, f"{v}/300", va="center", fontsize=5.3)
    panel(ax, "a")
    ax = axs[1]
    tn = {"edit_field": "Edit field", "edit_and_fix_merkle": "Edit + fix Merkle", "delete_record": "Delete record",
          "reorder_records": "Reorder records", "insert_forged_record": "Insert forged", "replay_record": "Replay record",
          "replace_block": "Rebuild block", "truncate_tail": "Truncate tail"}
    yy = np.arange(len(tam))
    ax.barh(yy - 0.18, tam.detection_rate * 100, height=0.34, color=C["blue"], label="Detected")
    ax.barh(yy + 0.18, tam.localised_to_block.fillna(0) * 100, height=0.34, color=C["aqua"], label="Localised to block")
    ax.set_yticks(yy, [tn[a] for a in tam.attack]), ax.invert_yaxis()
    ax.set_xlabel("Attacks (%), 100 trials each"), ax.set_xlim(0, 110)
    ax.text(3, 7.18, "n/a (replica check)", fontsize=5, va="center")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, handlelength=1)
    panel(ax, "b")
    ax = axs[2]
    d4 = co[co.n == 4]
    for p, col in [(0.05, C["blue"]), (0.10, C["orange"]), (0.20, C["red"])]:
        d = d4[d4.p_compromise == p]
        ax.plot(d.k, d.analytic, marker="o", ms=2.5, lw=1, color=col, label=f"p = {p:.2f}")
        ax.scatter(d.k, d.monte_carlo.replace(0, np.nan), marker="x", s=10, color=col, lw=0.6)
    ks = np.array([1, 2, 3, 4])
    ax.plot(ks, 0.5 ** ks, color=C["gray"], lw=0.8, ls="--", label="(1/2)$^N$ (prior work)")
    ax.set_yscale("log"), ax.set_xticks(ks), ax.set_xlabel("Endorsements required, k (n = 4)")
    ax.set_ylabel("P(fraudulent record endorsed)")
    ax.legend(loc="lower left", handlelength=1.2, fontsize=5.4)
    panel(ax, "c")
    save(fig, "F11_ledger_security")


# --------------------------------------------------- F12 ledger performance
def f12_ledger_perf():
    tp = pd.read_csv(R / "ledger_throughput.csv")
    mk = pd.read_csv(R / "ledger_merkle.csv")
    fig, axs = plt.subplots(1, 4, figsize=(180 * MM, 48 * MM), gridspec_kw=dict(wspace=0.65))
    ax = axs[0]
    for k, col in [(1, C["gray"]), (3, C["blue"]), (4, C["orange"])]:
        d = tp[tp.endorsements_k == k]
        ax.plot(d.block_size, d.commit_tps, marker="o", ms=2.5, lw=1, color=col, label=f"k = {k}")
    ax.set_xscale("log", base=2), ax.set_xlabel("Records per block"), ax.set_ylabel("Commit throughput (records s$^{-1}$)")
    ax.set_ylim(0, None), ax.legend(loc="center right", handlelength=1.2)
    panel(ax, "a")
    ax = axs[1]
    for k, col in [(1, C["gray"]), (3, C["blue"]), (4, C["orange"])]:
        d = tp[tp.endorsements_k == k]
        ax.plot(d.block_size, d.audit_tps, marker="s", ms=2.5, lw=1, color=col, label=f"k = {k}")
    ax.set_xscale("log", base=2), ax.set_xlabel("Records per block"), ax.set_ylabel("Full-audit throughput (records s$^{-1}$)")
    ax.set_ylim(0, None)
    panel(ax, "b")
    ax = axs[2]
    ax.plot(mk.records, mk.proof_bytes, marker="o", ms=2.5, lw=1, color=C["blue"])
    ax.set_xscale("log"), ax.set_xlabel("Records in tree"), ax.set_ylabel("Inclusion-proof size (bytes)")
    ax.set_ylim(0, None)
    panel(ax, "c")
    ax = axs[3]
    ax.plot(mk.records, mk.verify_us, marker="o", ms=2.5, lw=1, color=C["aqua"])
    ax.set_xscale("log"), ax.set_xlabel("Records in tree"), ax.set_ylabel("Proof verification time (µs)")
    ax.set_ylim(0, None)
    panel(ax, "d")
    save(fig, "F12_ledger_performance")


def renamed():
    """Re-save existing figures under the new numbering."""
    import shutil
    for old, new in [("fig1_architecture", "F01_architecture"), ("fig2_performance", "F06_performance"),
                     ("fig4_conformal", "F09_conformal"), ("fig5_explanations", "F10_explanations")]:
        for ext in ("pdf", "png"):
            shutil.copy(F / f"{old}.{ext}", F / f"{new}.{ext}")


if __name__ == "__main__":
    for f in [f02_tmicx_layers, f03_ledger_detail, f04_protocol, f05_dataset, f07_typology_ablation,
              f08_unseen, f11_ledger_security, f12_ledger_perf, renamed]:
        f()
        print(f.__name__)
