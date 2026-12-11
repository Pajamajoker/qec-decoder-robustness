"""Projection: how much training data would the d=5 neural decoders need to match MWPM?

    python project.py

Inputs (all MEASURED):
  results/small/metrics/datasize.json   d=5, p=0.005 test error vs. training-set size (50k..2M)
  results/small/models, results/final/models   the same d=5, p=0.003 models trained with a
                                                15-epoch cap (small) and to convergence (final)
Outputs:
  results/final/metrics/projection.json
  results/final/figures/projection.png

Method: fit a power law  LER(n) = A * n^(-b)  (a straight line in log-log) to the measured points,
using several subsets of the points to get a range, and solve LER(n*) = LER_MWPM.
ASSUMPTIONS / CAVEATS (printed on the figure and in the JSON):
  * pure power law with no error floor -> optimistic (a floor would push n* higher or to infinity);
  * the 'small' data-scaling runs used a fixed 15-epoch cap, so small training sets were trained
    for fewer gradient steps; this steepens the measured slope and also makes the projection optimistic;
  * extrapolation beyond 2M samples is an estimate, not a measurement.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from qecml import data, decoders, models, train  # noqa: E402
from qecml.plots import COLOR, TEXT2  # noqa: E402  (also applies the shared plot style)
from qecml.utils import ler, load_json, save_json  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_FIG = os.path.join(ROOT, "results", "final", "figures", "projection.png")
OUT_JSON = os.path.join(ROOT, "results", "final", "metrics", "projection.json")


def fit_powerlaw(n, y):
    b, a = np.polyfit(np.log10(n), np.log10(y), 1)  # log10 y = a + b log10 n
    return a, b


def crossing(a, b, target):
    return 10 ** ((np.log10(target) - a) / b) if b < 0 else np.inf


def projection(rows):
    out = {}
    mw = rows[0]["mwpm_ler"]
    for kind in ("MLP", "CNN"):
        pts = sorted([r for r in rows if r["kind"] == kind], key=lambda r: r["n_train"])
        n = np.array([r["n_train"] for r in pts], float)
        y = np.array([r["test_ler"] for r in pts])
        fits = {}
        for k in (3, 4, len(n)):                     # last-k points; different subsets -> a range
            a, b = fit_powerlaw(n[-k:], y[-k:])
            fits[f"last{k}"] = {"a": a, "slope": b, "n_star": crossing(a, b, mw)}
        stars = [f["n_star"] for f in fits.values()]
        out[kind] = {"n": n.tolist(), "ler": y.tolist(), "fits": fits,
                     "n_star_min": float(min(stars)), "n_star_max": float(max(stars))}
    out["mwpm_ler"] = mw
    out["p"], out["d"] = rows[0]["p"], rows[0]["d"]
    return out


def converged_vs_capped():
    """Measured: same architecture & data at d=5, p=0.003; 15-epoch cap (small) vs. converged + tuned (final)."""
    train.set_device("auto")
    d, p = 5, 0.003
    c = data.make_circuit(d, p)
    X, y = data.load(os.path.join(ROOT, "data", "final"), d, p, "test")
    grid = data.detector_grid(c)
    res = {"MWPM": ler(decoders.MWPM(c).predict(X), y)}
    for run in ("small", "final"):
        for kind in ("mlp", "cnn"):
            path = os.path.join(ROOT, "results", run, "models", f"{kind}_d5_p0.003.pt")
            if not os.path.exists(path):
                continue
            ck = torch.load(path, weights_only=False, map_location="cpu")
            m = models.build(kind, c.num_detectors, grid, ck["params"])
            m.load_state_dict(ck["state"])
            m.to(train.DEVICE).eval()
            res[f"{kind.upper()} {run}"] = ler(train.predict(m, X), y) + (ck["info"]["epochs_run"],)
    return res


def main():
    rows = load_json(os.path.join(ROOT, "results", "small", "metrics", "datasize.json"))
    proj = projection(rows)
    cvc = converged_vs_capped()
    proj["converged_vs_capped_d5_p0.003"] = {k: list(v) for k, v in cvc.items()}
    proj["assumptions"] = [
        "pure power law, no error floor (optimistic)",
        "data-scaling points used a fixed 15-epoch cap; small sets under-trained (optimistic slope)",
        "the same cap inflates every measured point; converged training was measured 20-45% better at d=5 p=0.003 (pessimistic level)",
        "values beyond 2M training samples are extrapolated, not measured",
    ]
    save_json(proj, OUT_JSON)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
    mw = proj["mwpm_ler"]
    xs = np.logspace(4.5, 8.3, 200)
    for kind in ("MLP", "CNN"):
        P = proj[kind]
        ax.plot(P["n"], P["ler"], "o", color=COLOR[kind], label=f"{kind} (measured)", zorder=3)
        lines = [10 ** (f["a"] + f["slope"] * np.log10(xs)) for f in P["fits"].values()]
        lo, hi = np.min(lines, axis=0), np.max(lines, axis=0)
        sel = xs >= P["n"][-1]
        ax.fill_between(xs[sel], lo[sel], hi[sel], color=COLOR[kind], alpha=0.15, lw=0)
        f = P["fits"]["last4"]
        ax.plot(xs, 10 ** (f["a"] + f["slope"] * np.log10(xs)), "--", color=COLOR[kind], lw=1.5,
                label=f"{kind} power-law fit (slope {f['slope']:.2f})")
        ax.annotate(f"{kind}: ~{P['n_star_min'] / 1e6:.0f}-{P['n_star_max'] / 1e6:.0f}M\n(projected)",
                    (np.sqrt(P["n_star_min"] * P["n_star_max"]), mw), xytext=(0, -38 if kind == "CNN" else 22),
                    textcoords="offset points", ha="center", fontsize=7.5, color=TEXT2,
                    arrowprops={"arrowstyle": "-", "color": TEXT2, "lw": 0.6})
    ax.axhline(mw, color=COLOR["MWPM"], lw=1.5, label="Matching (MWPM)")
    ax.axvspan(proj["CNN"]["n"][-1], xs[-1], color="#f2f2f2", zorder=0)
    ax.text(3.2e6, ax.get_ylim()[1] if False else 0.075, "PROJECTED\n(extrapolated)", fontsize=8,
            color=TEXT2, va="top")
    ax.set(xscale="log", yscale="log", xlabel="training samples", ylabel="logical error rate (test)",
           title=f"Projected data needed to reach MWPM, d=5, p={proj['p']:g}")
    ax.legend(fontsize=7, loc="lower left")

    labels, vals, errs, cols = [], [], [], []
    for k, v in cvc.items():
        name = k.split()[0]
        labels.append({"MWPM": "Matching", "MLP small": "MLP\n15-ep cap", "MLP final": "MLP\nconverged",
                       "CNN small": "CNN\n15-ep cap", "CNN final": "CNN\nconverged"}[k])
        vals.append(v[0])
        errs.append(v[1])
        cols.append(COLOR["MWPM" if name == "MWPM" else name])
    order = [labels.index(x) for x in ["Matching", "MLP\n15-ep cap", "MLP\nconverged", "CNN\n15-ep cap",
                                       "CNN\nconverged"] if x in labels]
    xpos = np.arange(len(order))
    bx.bar(xpos, [vals[i] for i in order], yerr=[errs[i] for i in order], color=[cols[i] for i in order],
           width=0.62, capsize=3, edgecolor="white", linewidth=2)
    for x, i in zip(xpos, order):
        alpha = 0.55 if "cap" in labels[i] else 1.0
        bx.patches[list(xpos).index(x)].set_alpha(alpha)
        bx.annotate(f"{vals[i]:.4f}", (x, vals[i]), xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=7.5, color=TEXT2)
    bx.set_xticks(xpos, [labels[i] for i in order], fontsize=7.5)
    bx.set(ylabel="logical error rate (test)", title="Measured: effect of training to convergence\n(d=5, p=0.003)")
    bx.grid(axis="x", visible=False)
    fig.text(0.01, -0.06, "Left: dots are measured; dashed lines and shaded bands are power-law extrapolations "
             "(band = fits to different subsets of points). Optimistic: assumes no error floor, and the measured "
             "small-data points\nwere trained with a fixed 15-epoch cap. Right: same architecture and data, "
             "trained with a 15-epoch cap vs. to convergence with tuned hyperparameters (1M test shots).",
             fontsize=7, color=TEXT2)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight", facecolor="white")
    print("wrote", OUT_FIG)
    for kind in ("MLP", "CNN"):
        P = proj[kind]
        print(f"{kind}: slopes " + ", ".join(f"{k}={f['slope']:.3f}" for k, f in P["fits"].items())
              + f" -> n* = {P['n_star_min'] / 1e6:.1f}M .. {P['n_star_max'] / 1e6:.1f}M (MWPM {mw:.4f})")
    for k, v in cvc.items():
        print(f"  {k}: test LER {v[0]:.5f} +/- {v[1]:.5f}" + (f" ({v[2]} epochs)" if len(v) > 2 else ""))


if __name__ == "__main__":
    main()
