"""Figures for the report. Reads results/<name>/metrics/*.json, writes results/<name>/figures/*.png.

Color follows the decoder (fixed slot order), never rank. Noise-augmented variants share their
base decoder's hue and are distinguished by a dashed line, so identity never relies on color alone.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .utils import load_json, ptag  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"MWPM": "#257de0", "MLP": "#f47230", "CNN": "#00b894", "LogReg": "#f2a600", "Always-0": "#9c9c9c"}
KIND_LABEL = {"mlp": "MLP", "cnn": "CNN"}
LABEL = {"MWPM": "Matching (MWPM)"}
SEQ = ["#9dc8f7", "#519ced", "#1b64be", "#0e3d7e"]  # ordinal blue ramp for train noise rates

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "font.size": 9,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 5,
})


def _style(tag):
    return "--" if tag == "aug" else "-"


def _label(name, tag):
    return f"{name} (noise-aug)" if tag == "aug" else name


def _err(ax, x, y, se, color, ls="-", label=None, marker="o"):
    y, se = np.asarray(y), np.asarray(se)
    ax.plot(x, y, ls, color=color, marker=marker, label=label)
    ax.fill_between(x, np.maximum(y - se, 1e-6), y + se, color=color, alpha=0.12, lw=0)


def _save(fig, ctx, name):
    path = os.path.join(ctx.out, "figures", name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    ctx.log(f"    wrote {os.path.relpath(path, os.path.dirname(ctx.out))}")


def fig_ler_vs_p(ctx, rows):
    ds = ctx.cfg["distances"]
    fig, axes = plt.subplots(1, len(ds), figsize=(4.2 * len(ds), 3.4), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], ds):
        series = [("Always-0", "-"), ("MWPM", None), ("LogReg", None)]
        series += [(n, None) for n in ("MLP", "CNN")] + [(n, "aug") for n in ("MLP", "CNN")]
        for name, tag in series:
            pts = [r for r in rows if r["d"] == d and r["decoder"] == name and
                   (r["train"] == (tag or ptag(r["test_p"])) if tag != "-" else True)]
            if not pts:
                continue
            pts.sort(key=lambda r: r["test_p"])
            ls = ":" if name == "Always-0" else _style(tag)
            _err(ax, [r["test_p"] for r in pts], [r["ler"] for r in pts], [r["se"] for r in pts],
                 COLOR[name], ls, _label(name, tag))
        ax.set(xscale="log", yscale="log", title=f"Distance {d}", xlabel="physical error rate p")
        ax.set_xticks(ctx.cfg["noise"], [f"{p:g}" for p in ctx.cfg["noise"]])
        ax.minorticks_off()
    axes[0][0].set_ylabel("logical error rate (test)")
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("Logical error rate vs. physical noise (decoders trained at the test noise rate)",
                 x=0.02, ha="left", fontsize=10)
    _save(fig, ctx, "ler_vs_noise.png")


def fig_drift(ctx, rows):
    ds, noise = ctx.cfg["distances"], ctx.cfg["noise"]
    names = ["MWPM", "MLP", "CNN"]
    fig, axes = plt.subplots(len(ds), len(names), figsize=(3.6 * len(names), 3.0 * len(ds)),
                             sharex=True, squeeze=False)
    for i, d in enumerate(ds):
        for j, name in enumerate(names):
            ax = axes[i][j]
            tags = [ptag(p) for p in noise] + (["aug"] if name != "MWPM" else [])
            for k, tag in enumerate(tags):
                pts = sorted([r for r in rows if r["d"] == d and r["decoder"] == name and r["train"] == tag],
                             key=lambda r: r["test_p"])
                if not pts:
                    continue
                color = COLOR[name] if tag == "aug" else SEQ[min(k, len(SEQ) - 1) + (len(SEQ) - len(noise))]
                lab = "trained on mixture" if tag == "aug" else f"trained at p={tag[1:]}"
                if name == "MWPM" and tag != "aug":
                    lab = f"weights for p={tag[1:]}"
                _err(ax, [r["test_p"] for r in pts], [r["ler"] for r in pts], [r["se"] for r in pts],
                     color, _style(tag), lab)
            ax.set(xscale="log", yscale="log", title=f"{name}, d={d}")
            ax.set_xticks(noise, [f"{p:g}" for p in noise])
            ax.minorticks_off()
            if i == len(ds) - 1:
                ax.set_xlabel("test physical error rate p")
            if j == 0:
                ax.set_ylabel("logical error rate")
            if i == 0:
                ax.legend(fontsize=7)
    fig.suptitle("Noise drift: train at one noise rate, test at others", x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    _save(fig, ctx, "noise_drift.png")


def fig_capacity(ctx, rows):
    ds = ctx.cfg["distances"]
    fig, axes = plt.subplots(1, len(ds), figsize=(4.2 * len(ds), 3.4), squeeze=False)
    for ax, d in zip(axes[0], ds):
        pts = sorted([r for r in rows if r["d"] == d], key=lambda r: r["n_params"])
        if not pts:
            continue
        x = [r["n_params"] for r in pts]
        ax.plot(x, [r["train_ler"] for r in pts], "-o", color=SEQ[1], label="train")
        ax.plot(x, [r["val_ler"] for r in pts], "-o", color=SEQ[3], label="validation")
        _err(ax, x, [r["test_ler"] for r in pts], [r["test_se"] for r in pts], COLOR["MLP"], "-", "test")
        ax.axhline(pts[0]["mwpm_ler"], color=COLOR["MWPM"], ls="--", lw=1.5, label="MWPM (test)")
        for r in pts:
            ax.annotate(f"h={r['hidden']}", (r["n_params"], r["train_ler"]), textcoords="offset points",
                        xytext=(0, -13), ha="center", fontsize=7, color=TEXT2)
        ax.set(xscale="log", title=f"MLP capacity, d={d}, p={pts[0]['p']:g}",
               xlabel="trainable parameters", ylabel="logical error rate")
        ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, ctx, "capacity.png")


def fig_attack(ctx, rows):
    ds, p = ctx.cfg["distances"], ctx.cfg["attack"]["p"]
    fig, axes = plt.subplots(2, len(ds), figsize=(4.4 * len(ds), 6.4), sharey=True, squeeze=False)
    for j, d in enumerate(ds):
        R = [r for r in rows if r["d"] == d]
        # top: white-box attacks (and their transfer to MWPM)
        ax = axes[0][j]
        for name in ("MLP", "CNN"):
            for tag in (ptag(p), "aug"):
                pts = sorted([r for r in R if r["attack"] == "whitebox" and r["decoder"] == name and r["train"] == tag],
                             key=lambda r: r["k"])
                if pts:
                    _err(ax, [r["k"] for r in pts], [r["ler"] for r in pts], [r["se"] for r in pts],
                         COLOR[name], _style(tag), _label(name, tag))
        tr = sorted([r for r in R if r["attack"] == f"transfer:MLP-{ptag(p)}"], key=lambda r: r["k"])
        if tr:
            _err(ax, [r["k"] for r in tr], [r["ler"] for r in tr], [r["se"] for r in tr], COLOR["MWPM"], ":",
                 "MWPM on MLP's attack", marker="s")
        ex = sorted([r for r in R if r["attack"] == "whitebox" and r["decoder"] == "MWPM"], key=lambda r: r["k"])
        if ex:
            _err(ax, [r["k"] for r in ex], [r["ler"] for r in ex], [r["se"] for r in ex], COLOR["MWPM"], "-",
                 "MWPM, own worst single fault", marker="D")
        ax.set(title=f"Targeted faults, d={d}", ylim=(-0.03, 1.03))
        if j == 0:
            ax.set_ylabel("logical error rate (attacked)")
        if j == len(ds) - 1:
            ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
        # bottom: random extra faults
        ax = axes[1][j]
        for name, tag in [("MWPM", ptag(p)), ("LogReg", ptag(p)), ("MLP", ptag(p)), ("CNN", ptag(p)),
                          ("MLP", "aug"), ("CNN", "aug")]:
            pts = sorted([r for r in R if r["attack"] == "random" and r["decoder"] == name and r["train"] == tag],
                         key=lambda r: r["k"])
            if pts:
                _err(ax, [r["k"] for r in pts], [r["ler"] for r in pts], [r["se"] for r in pts],
                     COLOR[name], _style(tag), _label(name, tag))
        ax.set(title=f"Random extra faults, d={d}", xlabel="faults inserted (k)")
        if j == 0:
            ax.set_ylabel("logical error rate")
        if j == len(ds) - 1:
            ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
        for a in axes[:, j]:
            a.set_xticks(range(ctx.cfg["attack"]["k_max"] + 1))
    fig.suptitle(f"Robustness to inserted physical faults (p={p:g}, {ctx.cfg['attack']['n_samples']} test shots)",
                 x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    _save(fig, ctx, "attack.png")


def fig_latency(ctx, rows):
    p = ptag(ctx.cfg["attack"]["p"])
    pts = [r for r in rows if r["test_p"] == ctx.cfg["attack"]["p"] and r["train"] in (p,)]
    if not pts:
        return
    ds = ctx.cfg["distances"]
    names = ["MWPM", "LogReg", "MLP", "CNN"]
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    h = 0.8 / len(ds)
    for i, d in enumerate(ds):
        vals = [next((r["us_per_shot"] for r in pts if r["d"] == d and r["decoder"] == n), np.nan) for n in names]
        y = np.arange(len(names)) + i * h
        ax.barh(y, vals, height=h * 0.9, color=SEQ[1 + 2 * i] if len(ds) <= 2 else SEQ[i], label=f"d={d}")
        for yy, v in zip(y, vals):
            ax.annotate(f"{v:.2f}", (v, yy), xytext=(3, 0), textcoords="offset points", va="center",
                        fontsize=7, color=TEXT2)
    ax.set_yticks(np.arange(len(names)) + h * (len(ds) - 1) / 2, names)
    ax.set(xscale="log", xlabel="µs per shot (batched, CPU)", title="Decoding time")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=7)
    _save(fig, ctx, "latency.png")


def fig_datasize(ctx, rows):
    ds = sorted({r["d"] for r in rows})
    fig, axes = plt.subplots(1, len(ds), figsize=(4.6 * len(ds), 3.4), squeeze=False)
    for ax, d in zip(axes[0], ds):
        R = [r for r in rows if r["d"] == d]
        for name in ("MLP", "CNN"):
            pts = sorted([r for r in R if r["kind"] == name], key=lambda r: r["n_train"])
            if pts:
                _err(ax, [r["n_train"] for r in pts], [r["test_ler"] for r in pts], [r["test_se"] for r in pts],
                     COLOR[name], "-", name)
        ax.axhline(R[0]["mwpm_ler"], color=COLOR["MWPM"], ls="--", lw=1.5, label="MWPM")
        ax.set(xscale="log", yscale="log", xlabel="training samples", ylabel="logical error rate (test)",
               title=f"Data scaling, d={d}, p={R[0]['p']:g}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, ctx, "data_scaling.png")


def fig_tuning(ctx, tun):
    rows, grid = tun["rows"], tun["grid"]
    tg = sorted({(r["kind"], r["d"]) for r in rows}, key=lambda t: (t[1], t[0]))
    fig, axes = plt.subplots(1, len(tg), figsize=(3.3 * len(tg), 3.0), squeeze=False)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#519ced", "#1757ac", "#0e3d7e"])
    for ax, (kind, d) in zip(axes[0], tg):
        lrs, dos = grid["lr"], grid["dropout"]
        Z = np.array([[next(r["val_ler"] for r in rows if r["kind"] == kind and r["d"] == d and r["lr"] == lr
                            and r["dropout"] == do) for do in dos] for lr in lrs])
        ax.imshow(Z, cmap=cmap, aspect="auto")
        best = tun["best"][f"{kind}:{d}"]
        for i, lr in enumerate(lrs):
            for j, do in enumerate(dos):
                is_best = lr == best["lr"] and do == best["dropout"]
                dark = Z[i, j] > Z.min() + 0.55 * (Z.max() - Z.min() + 1e-12)
                ax.text(j, i, f"{Z[i, j]:.4f}" + ("\n(best)" if is_best else ""), ha="center", va="center",
                        fontsize=7, color="white" if dark else TEXT, fontweight="bold" if is_best else "normal")
        ax.set_xticks(range(len(dos)), [f"{x:g}" for x in dos])
        ax.set_yticks(range(len(lrs)), [f"{x:g}" for x in lrs])
        ax.set(xlabel="dropout", ylabel="learning rate", title=f"{KIND_LABEL[kind]}, d={d}")
        ax.grid(False)
    fig.suptitle("Hyperparameter search: validation error rate (lower is better; chosen on validation loss)",
                 x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    _save(fig, ctx, "tuning.png")


def fig_training_curves(ctx):
    import torch
    p = ptag(ctx.cfg["attack"]["p"])
    ds = ctx.cfg["distances"]
    fig, axes = plt.subplots(1, len(ds), figsize=(4.4 * len(ds), 3.3), squeeze=False)
    for ax, d in zip(axes[0], ds):
        for kind in ctx.cfg["models"]:
            path = ctx.model_path(kind, d, p)
            if not os.path.exists(path):
                continue
            h = torch.load(path, weights_only=False, map_location="cpu")["info"]["history"]
            ep = [x["epoch"] for x in h]
            name = KIND_LABEL[kind]
            ax.plot(ep, [x["train_loss"] for x in h], ":", color=COLOR[name], lw=1.5, label=f"{name} train")
            ax.plot(ep, [x["val_loss"] for x in h], "-", color=COLOR[name], label=f"{name} validation")
            drops = [x["epoch"] for a, x in zip(h, h[1:]) if x["lr"] < a["lr"]]
            for e in drops:
                ax.axvline(e, color=COLOR[name], lw=0.6, alpha=0.4)
        ax.set(title=f"Training curves, d={d}, p={p[1:]}", xlabel="epoch", ylabel="BCE loss")
        ax.legend(fontsize=7)
    fig.text(0.02, -0.02, "Thin vertical lines: learning rate halved (ReduceLROnPlateau). "
             "Training stops when validation loss has not improved for 4 epochs.", fontsize=7, color=TEXT2)
    fig.tight_layout()
    _save(fig, ctx, "training_curves.png")


def fig_seeds(ctx, rows):
    keys = sorted({(r["d"], r["p"]) for r in rows})
    fig, axes = plt.subplots(1, len(keys), figsize=(3.6 * len(keys), 3.2), squeeze=False)
    for ax, (d, p) in zip(axes[0], keys):
        R = [r for r in rows if r["d"] == d and r["p"] == p]
        names = sorted({r["kind"] for r in R}, key=["MLP", "CNN"].index)
        for i, n in enumerate(names):
            v = [r["test_ler"] for r in R if r["kind"] == n]
            ax.scatter([i] * len(v), v, color=COLOR[n], s=36, zorder=3, edgecolor="white", linewidth=1.5)
            ax.errorbar(i + 0.18, np.mean(v), yerr=np.std(v, ddof=1) if len(v) > 1 else 0, fmt="s",
                        color=COLOR[n], capsize=4, ms=6)
        ax.axhline(R[0]["mwpm_ler"], color=COLOR["MWPM"], ls="--", lw=1.5, label=LABEL["MWPM"])
        ax.set_xticks(range(len(names)), names)
        ax.set_xlim(-0.6, len(names) - 0.2)
        ax.set(title=f"Seed variation, d={d}, p={p:g}", ylabel="logical error rate (test)")
        ax.legend(fontsize=7)
    fig.text(0.02, -0.03, "Dots: individual training seeds. Squares: mean +/- 1 std across seeds.",
             fontsize=7, color=TEXT2)
    fig.tight_layout()
    _save(fig, ctx, "seeds.png")


def stage_plots(ctx):
    m = lambda n: os.path.join(ctx.out, "metrics", f"{n}.json")  # noqa: E731
    if os.path.exists(m("eval")):
        ev = load_json(m("eval"))
        fig_ler_vs_p(ctx, ev)
        fig_drift(ctx, ev)
    if os.path.exists(m("capacity")):
        fig_capacity(ctx, load_json(m("capacity")))
    if os.path.exists(m("attack")):
        fig_attack(ctx, load_json(m("attack")))
    if os.path.exists(m("datasize")):
        fig_datasize(ctx, load_json(m("datasize")))
    if os.path.exists(m("tuning")):
        fig_tuning(ctx, load_json(m("tuning")))
    if os.path.exists(m("seeds")):
        fig_seeds(ctx, load_json(m("seeds")))
    fig_training_curves(ctx)
    if os.path.exists(m("latency")):
        fig_latency(ctx, load_json(m("latency")))
