"""All figures for the slide deck, from the saved metrics and checkpoints.

    .venv/Scripts/python deliverables/pptx/make_figures.py

Writes PNGs to deliverables/pptx/fig/. Sources:
  results/final/metrics/{eval,seeds,attack,tuning,latency,classification}.json  (d=3 and d=5, converged)
  results/final/metrics/histories_p0.005.json  (training histories, extracted from results/final/models/*_p0.005.pt)
  results/small/metrics/{capacity,datasize}.json  (width sweep and data-size sweep, 15-epoch run)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

OUT = os.path.join(os.path.dirname(__file__), "fig")
os.makedirs(OUT, exist_ok=True)
FM = os.path.join(ROOT, "results", "final", "metrics")
SM = os.path.join(ROOT, "results", "small", "metrics")
load = lambda d, f: json.load(open(os.path.join(d, f + ".json")))

COL = {"MWPM": "#2a78d6", "MLP": "#eb6834", "CNN": "#1baf7a", "LogReg": "#8e8e95", "Always-0": "#b9b9bf"}
LBL = {"MWPM": "MWPM (matching)", "MLP": "MLP", "CNN": "CNN", "LogReg": "Logistic regression", "Always-0": "Always-0"}
INK, MUTED, GRID = "#1f2430", "#6b7080", "#e6e7eb"
PS = [0.003, 0.005, 0.008]

plt.rcParams.update({
    "font.family": "Calibri", "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.labelsize": 13, "axes.edgecolor": "#9aa0ad", "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight", "axes.titlepad": 10})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)
    print("wrote", name)


EV = load(FM, "eval")


def ev(d, dec, train, p):
    for r in EV:
        if r["d"] == d and r["decoder"] == dec and r["train"] == train and abs(r["test_p"] - p) < 1e-9:
            return r["ler"], r["se"]
    return None, None


def matched(d, dec, p):
    return ev(d, dec, "-" if dec == "Always-0" else f"p{p:g}", p)


# ---------------------------------------------------------------- 1. what one example looks like
def fig_examples():
    z = np.load(os.path.join(ROOT, "data", "final", "d3_p0.005_test.npz"))
    X, y = z["X"], z["y"]
    rng = np.random.default_rng(3)
    nz = np.where(X.sum(1) > 0)[0]
    pos = rng.choice(nz[y[nz] == 1], 6, replace=False)
    neg = rng.choice(nz[y[nz] == 0], 7, replace=False)
    zero = np.where(X.sum(1) == 0)[0][:1]
    idx = np.concatenate([zero, neg, pos])
    idx = idx[np.argsort(y[idx], kind="stable")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 5.2), gridspec_kw={"width_ratios": [24, 1.6], "wspace": 0.04})
    a.imshow(X[idx], cmap=matplotlib.colors.ListedColormap(["#f1f2f5", "#22304a"]), aspect="auto")
    a.set_xticks(np.arange(-.5, 24, 1), minor=True); a.set_yticks(np.arange(-.5, len(idx), 1), minor=True)
    a.grid(which="minor", color="white", linewidth=1.5); a.grid(which="major", visible=False)
    a.tick_params(which="both", length=0)
    a.set_xticks([0, 7, 15, 23]); a.set_xticklabels(["1", "8", "16", "24"])
    a.set_yticks(range(len(idx))); a.set_yticklabels([f"shot {i+1}" for i in range(len(idx))], fontsize=11)
    a.set_xlabel("input features x: 24 detector bits (dark = alarm fired)")
    b.imshow(y[idx][:, None], cmap=matplotlib.colors.ListedColormap(["#d9dbe1", "#e4572e"]), aspect="auto", vmin=0, vmax=1)
    for i, v in enumerate(y[idx]):
        b.text(0, i, str(v), ha="center", va="center", color="white" if v else INK, fontsize=12, fontweight="bold")
    b.set_xticks([0]); b.set_xticklabels(["y"], fontsize=13, fontweight="bold", color=INK); b.set_yticks([])
    b.grid(False); b.tick_params(length=0)
    for s in b.spines.values(): s.set_visible(False)
    for s in a.spines.values(): s.set_visible(False)
    save(fig, "examples")


# ---------------------------------------------------------------- 2. class balance
def fig_balance():
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    w = 0.36
    for j, d in enumerate((3, 5)):
        r = [matched(d, "Always-0", p)[0] for p in PS]
        xs = np.arange(3) + (j - .5) * w
        ax.bar(xs, [v * 100 for v in r], w * 0.92, color=["#9fb3d1", "#22304a"][j], label=f"d = {d} ({[24, 120][j]} inputs)")
        for x, v in zip(xs, r):
            ax.text(x, v * 100 + 0.7, f"{v*100:.0f}%", ha="center", fontsize=12, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"p = {p*100:.1f}%" for p in PS])
    ax.set_ylabel("share of shots with y = 1 (%)"); ax.set_ylim(0, 36)
    ax.set_title("Positive class (logical flip) is the minority")
    ax.legend(loc="upper left"); ax.grid(axis="x", visible=False)
    save(fig, "balance")


# ---------------------------------------------------------------- 3. loss curves
def fig_loss():
    HIST = load(FM, "histories_p0.005")   # extracted from the checkpoints (keeps torch out of this script)
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.4), sharex=False)
    for i, d in enumerate((3, 5)):
        for j, k in enumerate(("mlp", "cnn")):
            ck = HIST[f"{k}_d{d}"]
            h = ck["history"]
            ep = [e["epoch"] for e in h]; tr = [e["train_loss"] for e in h]; va = [e["val_loss"] for e in h]
            ax, c = axs[i, j], COL[k.upper()]
            ax.plot(ep, tr, color=c, lw=2, ls="--", alpha=.8, label="training loss")
            ax.plot(ep, va, color=c, lw=2.6, label="validation loss")
            for e in range(1, len(h)):
                if h[e]["lr"] < h[e - 1]["lr"]:
                    ax.axvline(ep[e], color="#c98500", lw=1, ls=":", alpha=.9)
            b = int(np.argmin(va))
            ax.scatter([ep[b]], [va[b]], s=60, color=c, edgecolor="white", zorder=5, linewidth=1.5)
            lo, hi = min(min(tr), min(va)), np.percentile(tr + va, 92)
            ax.set_ylim(lo * 0.96, hi * 1.08)
            status = "early-stopped" if ck["converged"] else "time cap"
            ax.set_title(f"{k.upper()}, d = {d}  ·  {len(h)} epochs, {status}", fontsize=13.5)
            ax.set_xlabel("epoch"); ax.set_ylabel("BCE loss")
            if i == 0 and j == 0:
                ax.legend(loc="upper right", fontsize=11.5)
    fig.text(0.5, -0.01, "dotted lines: learning rate halved (ReduceLROnPlateau)  ·  dot: best validation epoch (weights kept)",
             ha="center", color=MUTED, fontsize=11.5)
    fig.tight_layout()
    save(fig, "loss_curves")


# ---------------------------------------------------------------- 4. hyperparameter grid
def fig_tuning():
    T = load(FM, "tuning")
    tg = [("mlp", 3), ("cnn", 3), ("mlp", 5), ("cnn", 5)]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (k, d) in zip(axs, tg):
        rows = [r for r in T["rows"] if r["kind"] == k and r["d"] == d]
        lrs = sorted({r["lr"] for r in rows}); dos = sorted({r["dropout"] for r in rows})
        M = np.full((len(dos), len(lrs)), np.nan)
        for r in rows:
            M[dos.index(r["dropout"]), lrs.index(r["lr"])] = r["val_loss"]
        ax.imshow(M, cmap="Blues_r", aspect="auto")
        best = np.unravel_index(np.nanargmin(M), M.shape)
        for (a, b), v in np.ndenumerate(M):
            ax.text(b, a, f"{v:.4f}", ha="center", va="center", fontsize=11,
                    color="white" if v < np.nanmedian(M) else INK, fontweight="bold" if (a, b) == best else "normal")
        ax.add_patch(plt.Rectangle((best[1] - .5, best[0] - .5), 1, 1, fill=False, ec="#e4572e", lw=2.5))
        ax.set_xticks(range(len(lrs))); ax.set_xticklabels([f"{v:g}" for v in lrs])
        ax.set_yticks(range(len(dos))); ax.set_yticklabels([f"{v:g}" for v in dos])
        ax.set_xlabel("learning rate"); ax.set_ylabel("dropout" if ax is axs[0] else "")
        n = rows[0]["n_train"]
        ax.set_title(f"{k.upper()}, d = {d}  ({n/1e6:g}M train)", fontsize=13); ax.grid(False)
    fig.suptitle("Validation loss for each setting (lower is better; red box = chosen)", y=1.04, fontsize=14, color=INK)
    fig.tight_layout()
    save(fig, "tuning")


# ---------------------------------------------------------------- 5. capacity (under/overfitting)
def fig_capacity():
    C = load(SM, "capacity")
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, d in zip(axs, (3, 5)):
        rows = sorted([r for r in C if r["d"] == d], key=lambda r: r["hidden"])
        h = [r["hidden"] for r in rows]
        ax.plot(h, [r["train_ler"] * 100 for r in rows], "o--", color=COL["MLP"], lw=2, alpha=.75, label="train error")
        ax.plot(h, [r["test_ler"] * 100 for r in rows], "o-", color=COL["MLP"], lw=2.6, label="test error")
        ax.axhline(rows[0]["mwpm_ler"] * 100, color=COL["MWPM"], lw=2.2, label="MWPM")
        ax.set_xscale("log", base=2); ax.set_xticks(h); ax.set_xticklabels([str(v) for v in h])
        ax.set_xlabel("MLP width (units per hidden layer)"); ax.set_ylabel("logical error rate (%)")
        ax.set_title(f"d = {d}  ({[24, 120][d == 5]} inputs, p = 0.5%)")
        last = rows[-1]
        if d == 5:
            ax.annotate("overfitting: train error\nfar below test error", xy=(h[-1] * 0.97, (last["train_ler"] + last["test_ler"]) * 50),
                        xytext=(h[1] * 1.15, 3.9), fontsize=12, color=INK, arrowprops=dict(arrowstyle="->", color=MUTED))
            ax.text(h[0] * 1.9, 5.35, "underfitting\n(too small)", fontsize=12, color=INK)
        ax.legend(loc="upper right" if d == 5 else "lower left", fontsize=11.5)
    fig.tight_layout()
    save(fig, "capacity")


# ---------------------------------------------------------------- 6. error vs noise
def fig_ler():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, d in zip(axs, (3, 5)):
        for dec in ("Always-0", "LogReg", "MWPM", "MLP", "CNN"):
            v = [matched(d, dec, p) for p in PS]
            y = np.array([a for a, _ in v]) * 100; e = np.array([b for _, b in v]) * 100
            ls = ":" if dec in ("Always-0", "LogReg") else "-"
            ax.errorbar(np.array(PS) * 100, y, yerr=e * 1.96, color=COL[dec], lw=2.4 if ls == "-" else 1.8, ls=ls,
                        marker="o", ms=6, capsize=3, label=LBL[dec])
        ax.set_yscale("log"); ax.set_xticks([0.3, 0.5, 0.8])
        ax.set_xlabel("physical noise level p (%)"); ax.set_ylabel("logical error rate (%) — log scale")
        ax.set_title(f"d = {d}  ({[24, 120][d == 5]} inputs)")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axs[0].legend(loc="lower right", fontsize=11)
    fig.text(0.5, -0.02, "1M held-out test shots per point · error bars = 95% binomial CI (smaller than markers for the good decoders)",
             ha="center", color=MUTED, fontsize=11.5)
    fig.tight_layout()
    save(fig, "ler_vs_noise")


# ---------------------------------------------------------------- 7. gap to MWPM, with seeds
def fig_gap():
    S = load(FM, "seeds")
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    groups = [(3, p) for p in PS] + [(5, p) for p in PS]
    w = 0.36
    for j, k in enumerate(("MLP", "CNN")):
        for i, (d, p) in enumerate(groups):
            mw = matched(d, "MWPM", p)[0]
            vals = [r["test_ler"] for r in S if r["d"] == d and abs(r["p"] - p) < 1e-9 and r["kind"] == k]
            if not vals:
                vals = [matched(d, k, p)[0]]
            rel = (np.array(vals) / mw - 1) * 100
            x = i + (j - .5) * w + (0.5 if d == 5 else 0)
            ax.bar(x, rel.mean(), w * 0.9, color=COL[k], label=k if i == 0 else None)
            if len(vals) > 1:
                ax.errorbar(x, rel.mean(), yerr=rel.std(ddof=1), color=INK, capsize=4, lw=1.6)
                ax.scatter([x] * len(rel), rel, s=14, color=INK, zorder=5)
            top = max(rel.max(), rel.mean()) if rel.mean() > 0 else min(rel.min(), rel.mean())
            ax.text(x, top + (2.5 if rel.mean() > 0 else -2.5), f"{rel.mean():+.0f}%", ha="center",
                    va="bottom" if rel.mean() > 0 else "top", fontsize=11, color=INK)
    ax.axhline(0, color=COL["MWPM"], lw=2.4)
    ax.text(-0.45, 2, "MWPM = 0", color=COL["MWPM"], fontsize=12, fontweight="bold", ha="left")
    ax.set_xticks([0, 1, 2, 3.5, 4.5, 5.5])
    ax.set_xticklabels([f"p={p*100:.1f}%" for p in PS] * 2)
    ax.text(1, -24, "d = 3 (24 inputs)", ha="center", fontsize=13, fontweight="bold", color=INK)
    ax.text(4.5, -24, "d = 5 (120 inputs)", ha="center", fontsize=13, fontweight="bold", color=INK)
    ax.set_ylim(-27, 100); ax.grid(axis="x", visible=False)
    ax.set_ylabel("error vs MWPM (%)  —  below 0 = better")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.92))
    fig.text(0.5, -0.03, "bars with dots: mean ± std over 3 training seeds (dots = individual seeds); other bars: single model",
             ha="center", color=MUTED, fontsize=11)
    save(fig, "gap_vs_mwpm")


# ---------------------------------------------------------------- 8. ROC / PR
def fig_roc_pr():
    C = load(FM, "classification")
    fig, axs = plt.subplots(2, 2, figsize=(10, 8.2))
    for i, d in enumerate(("3", "5")):
        c = C[d]
        a, b = axs[i, 0], axs[i, 1]
        for k in ("LogReg", "MLP", "CNN"):
            ls = "--" if k == "CNN" else "-"
            a.plot(c[k]["roc"][0], c[k]["roc"][1], color=COL[k], lw=2.4, ls=ls, label=f"{k} (AUC {c[k]['roc_auc']:.3f})")
            b.plot(c[k]["pr"][0], c[k]["pr"][1], color=COL[k], lw=2.4, ls=ls, label=f"{k} (AP {c[k]['pr_auc']:.3f})")
        m = c["MWPM"]
        a.scatter([m["fpr_point"]], [m["tpr_point"]], s=90, color=COL["MWPM"], edgecolor="white", zorder=6, label="MWPM (hard labels)")
        b.scatter([m["recall"]], [m["precision"]], s=90, color=COL["MWPM"], edgecolor="white", zorder=6, label="MWPM (hard labels)")
        base = c["MLP"]["positives"] / c["MLP"]["n"]
        b.axhline(base, color=MUTED, ls=":", lw=1.5); b.text(0.55, base + 0.02, f"chance = {base:.2f}", color=MUTED, fontsize=11)
        a.set_xlim(0, 0.04); a.set_ylim(0.8, 1.0)
        a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        a.set_xlabel("false-positive rate (zoomed)"); a.set_ylabel("true-positive rate")
        b.set_xlabel("recall"); b.set_ylabel("precision"); b.set_ylim(0, 1.02)
        a.set_title(f"ROC, d = {d}"); b.set_title(f"Precision–recall, d = {d}")
        a.legend(loc="lower right", fontsize=10.5); b.legend(loc="lower left", bbox_to_anchor=(0.02, 0.5), fontsize=10.5)
    fig.tight_layout()
    save(fig, "roc_pr")


# ---------------------------------------------------------------- 9. confusion matrices
def fig_confusion():
    C = load(FM, "classification")
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.8))
    for i, d in enumerate(("3", "5")):
        for j, k in enumerate(("MWPM", "MLP", "CNN")):
            cm = C[d][k]["confusion"]
            M = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
            R = M / M.sum(1, keepdims=True)
            ax = axs[i, j]
            ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
            for (a, b), v in np.ndenumerate(M):
                ax.text(b, a, f"{v:,}\n({R[a, b]*100:.1f}%)", ha="center", va="center", fontsize=12,
                        color="white" if R[a, b] > .5 else INK, fontweight="bold" if a != b else "normal")
            ax.set_xticks([0, 1]); ax.set_xticklabels(["pred 0", "pred 1"])
            ax.set_yticks([0, 1]); ax.set_yticklabels(["true 0", "true 1"]); ax.grid(False)
            err = C[d][k]["error"] * 100
            ax.set_title(f"{LBL[k] if k != 'MWPM' else 'MWPM'}, d = {d}  ·  error {err:.2f}%", fontsize=13, color=COL[k])
    fig.text(0.5, -0.01, "counts out of 1,000,000 test shots at p = 0.5%; row-normalised % in brackets; off-diagonal = mistakes",
             ha="center", color=MUTED, fontsize=11.5)
    fig.tight_layout()
    save(fig, "confusion")


# ---------------------------------------------------------------- 10. learning curve
def fig_learning():
    D = load(SM, "datasize")
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for k in ("MLP", "CNN"):
        rows = sorted([r for r in D if r["kind"] == k], key=lambda r: r["n_train"])
        ax.plot([r["n_train"] for r in rows], [r["test_ler"] * 100 for r in rows], "o-", color=COL[k], lw=2.2,
                alpha=.55, label=f"{k}, 15-epoch cap (earlier run)")
        conv = matched(5, k, 0.005)[0] * 100
        ax.scatter([2e6], [conv], s=140, marker="*", color=COL[k], edgecolor="white", zorder=6, label=f"{k}, trained to convergence")
    ax.axhline(matched(5, "MWPM", 0.005)[0] * 100, color=COL["MWPM"], lw=2.4, label="MWPM")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("training samples (log)"); ax.set_ylabel("test error (%) — log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yticks([1.5, 2, 3, 5, 10]); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title("Learning curve, d = 5, p = 0.5%")
    ax.legend(fontsize=10.5, loc="upper right")
    save(fig, "learning_curve")


# ---------------------------------------------------------------- 11. noise drift
def fig_drift():
    fig, axs = plt.subplots(1, 3, figsize=(12.4, 4.1))
    for ax, dec in zip(axs, ("MWPM", "MLP", "CNN")):
        trains = [f"p{p:g}" for p in PS] + ([] if dec == "MWPM" else ["aug"])
        M = np.full((len(trains), 3), np.nan)
        for a, t in enumerate(trains):
            for b, p in enumerate(PS):
                M[a, b] = ev(5, dec, t, p)[0] / matched(5, "MWPM", p)[0] * 100 - 100
        ax.imshow(M, cmap="Reds", vmin=0, vmax=110, aspect="auto")
        for (a, b), v in np.ndenumerate(M):
            ax.text(b, a, f"{v:+.0f}%", ha="center", va="center", fontsize=12.5, color="white" if v > 60 else INK,
                    fontweight="bold" if (t := trains[a]) == f"p{PS[b]:g}" else "normal")
            if trains[a] == f"p{PS[b]:g}":
                ax.add_patch(plt.Rectangle((b - .5, a - .5), 1, 1, fill=False, ec=INK, lw=1.8))
        ax.set_xticks(range(3)); ax.set_xticklabels([f"{p*100:.1f}%" for p in PS])
        ax.set_yticks(range(len(trains)))
        ax.set_yticklabels([("weights " if dec == "MWPM" else "trained ") + f"{float(t[1:])*100:.1f}%" if t != "aug" else "mixed noise" for t in trains])
        ax.set_xlabel("test noise level"); ax.grid(False)
        ax.set_title(dec if dec != "MWPM" else "MWPM", color=COL[dec])
    fig.suptitle("d = 5: error relative to MWPM built for the test noise  (boxed = trained on the test noise; darker = worse)", y=1.03, fontsize=14, color=INK)
    fig.tight_layout()
    save(fig, "drift")


# ---------------------------------------------------------------- 12. adversarial faults
def fig_attack():
    A = load(FM, "attack")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, d in zip(axs, (3, 5)):
        def series(att, dec, tr):
            rows = sorted([r for r in A if r["d"] == d and r["attack"] == att and r["decoder"] == dec and r["train"] == tr], key=lambda r: r["k"])
            return [r["k"] for r in rows], [r["ler"] * 100 for r in rows]
        for dec in ("MLP", "CNN"):
            k, y = series("whitebox", dec, "p0.005"); ax.plot(k, y, "o-", color=COL[dec], lw=2.6, label=f"{dec}, worst-case faults")
            k, y = series("whitebox", dec, "aug"); ax.plot(k, y, "o:", color=COL[dec], lw=1.8, alpha=.8, label=f"{dec} mixed-noise, worst-case")
            k, y = series("random", dec, "p0.005"); ax.plot(k, y, "s--", color=COL[dec], lw=1.4, alpha=.45, ms=5, label=f"{dec}, random faults")
        k, y = series("whitebox", "MWPM", "p0.005"); ax.plot(k, y, "D-", color=COL["MWPM"], lw=2.6, ms=7, label="MWPM, worst single fault")
        k, y = series("random", "MWPM", "p0.005"); ax.plot(k, y, "s--", color=COL["MWPM"], lw=1.4, alpha=.45, ms=5, label="MWPM, random faults")
        ax.set_xticks([0, 1, 2, 3]); ax.set_xlabel("number of extra physical faults inserted")
        ax.set_ylabel("logical error rate (%)"); ax.set_ylim(-3, 103)
        ax.set_title(f"d = {d}")
    axs[1].legend(fontsize=9.8, loc="center right", bbox_to_anchor=(1.62, 0.5))
    fig.text(0.42, -0.02, "worst-case = try every possible single fault, keep the one that most raises the decoder’s loss (greedy for 2–3)  ·  1,000 test shots, p = 0.5%",
             ha="center", color=MUTED, fontsize=11)
    fig.tight_layout()
    save(fig, "attack")


# ---------------------------------------------------------------- 13. latency
def fig_latency():
    L = load(FM, "latency")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    decs = ["MWPM", "MLP", "CNN"]
    w = .36
    for j, d in enumerate((3, 5)):
        v = [next(r["us_per_shot"] for r in L if r["d"] == d and r["decoder"] == k and r["train"] == "p0.005" and abs(r["test_p"] - .005) < 1e-9) for k in decs]
        xs = np.arange(3) + (j - .5) * w
        ax.bar(xs, v, w * .9, color=[COL[k] for k in decs], alpha=[.55, 1][j])
        for x, t in zip(xs, v):
            ax.text(x, t * 1.15, f"{t:.2g}", ha="center", fontsize=11)
    ax.set_yscale("log"); ax.set_xticks(range(3)); ax.set_xticklabels(["MWPM (CPU)", "MLP (GPU)", "CNN (GPU)"])
    ax.set_ylabel("µs per shot (batched, log)"); ax.set_title("Decoding time per shot (light = d 3, dark = d 5)")
    ax.grid(axis="x", visible=False)
    save(fig, "latency")


if __name__ == "__main__":
    for f in (fig_examples, fig_balance, fig_loss, fig_tuning, fig_capacity, fig_ler, fig_gap, fig_roc_pr,
              fig_confusion, fig_learning, fig_drift, fig_attack, fig_latency):
        f()
