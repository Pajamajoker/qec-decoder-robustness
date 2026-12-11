"""Experiment stages. Each stage reads the config, writes its outputs, and is skippable/re-runnable.

Outputs under results/<config name>/:
  models/            trained decoders (torch .pt, sklearn .joblib)
  metrics/*.json     raw numbers for every figure
  figures/*.png      plots (see plots.py)
"""
import os

import joblib
import numpy as np
import torch

from . import attacks, data, decoders, models, train
from .utils import Timer, ler, load_json, per_d, ptag, save_json, set_seed

KIND_NAME = {"mlp": "MLP", "cnn": "CNN"}


class Ctx:
    def __init__(self, cfg, root=".", force=False, log=print):
        self.cfg, self.force, self.log = cfg, force, log
        self.data_dir = os.path.join(root, "data", cfg["name"])
        self.out = os.path.join(root, "results", cfg["name"])
        for sub in ("models", "metrics", "figures"):
            os.makedirs(os.path.join(self.out, sub), exist_ok=True)
        self._grid = {}

    def grid(self, d):
        if d not in self._grid:
            c = data.make_circuit(d, self.cfg["noise"][0])
            self._grid[d] = (c.num_detectors, data.detector_grid(c))
        return self._grid[d]

    def _tuned(self, kind, d):
        """Best (lr, dropout) from the tuning stage, if it has been run."""
        path = self.metrics_path("tuning")
        if not os.path.exists(path):
            return None
        best = load_json(path)["best"]
        key = f"{kind}:{d}"
        key = self.cfg.get("tune", {}).get("share", {}).get(key, key)
        return best.get(key)

    def params(self, kind, d):
        p = {k: per_d(v, d) for k, v in self.cfg[kind].items()}
        t = self._tuned(kind, d)
        if t:
            p["dropout"] = t["dropout"]
        return p

    def train_cfg(self, kind, d):
        tc = dict(self.cfg["train"])
        t = self._tuned(kind, d)
        if t:
            tc["lr"] = t["lr"]
        return tc

    def model_path(self, kind, d, tag):
        ext = "joblib" if kind == "logreg" else "pt"
        return os.path.join(self.out, "models", f"{kind}_d{d}_{tag}.{ext}")

    def metrics_path(self, name):
        return os.path.join(self.out, "metrics", f"{name}.json")

    def train_tags(self):
        tags = [ptag(p) for p in self.cfg["noise"]]
        if self.cfg.get("augment", {}).get("enabled", False):
            tags.append("aug")
        return tags


def save_merged(rows, path, distances):
    """Save rows, keeping rows already on disk for distances this run did not touch."""
    old = load_json(path) if os.path.exists(path) else []
    save_json([r for r in old if r.get("d") not in distances] + rows, path)


# ----------------------------------------------------------------------------- training

def train_torch(ctx, kind, d, tag, Xtr, ytr, Xva, yva, params=None, tcfg=None, seed=None, max_epochs=None):
    path = ctx.model_path(kind, d, tag)
    if os.path.exists(path) and not ctx.force:
        return
    n_det, grid = ctx.grid(d)
    params = params or ctx.params(kind, d)
    tcfg = dict(tcfg or ctx.train_cfg(kind, d))
    if isinstance(tcfg.get("time_budget"), dict):          # per-model-kind time cap
        tcfg["time_budget"] = tcfg["time_budget"].get(kind)
    trivial = min(float(np.mean(yva)), 1 - float(np.mean(yva)))     # always-predict-majority error
    for attempt in range(3):
        set_seed((ctx.cfg["seed"] if seed is None else seed) + 1000 * attempt)
        m = models.build(kind, n_det, grid, params)
        info = train.fit(m, Xtr, ytr, Xva, yva, tcfg, log=ctx.log, max_epochs=max_epochs,
                         tag=f"{kind} d={d} {tag} ({models.n_params(m):,} params)")
        v = min(h["val_ler"] for h in info["history"])
        if v < 0.95 * trivial:
            break
        # collapsed to a constant prediction (dead network): retry with a 3x lower learning rate
        ctx.log(f"    {kind} d={d} {tag}: collapsed (val LER {v:.4f} vs trivial {trivial:.4f}); "
                f"retrying with lr {tcfg['lr'] / 3:g}")
        tcfg = dict(tcfg, lr=tcfg["lr"] / 3)
    info["attempts"] = attempt + 1
    info["lr"] = tcfg["lr"]
    n = min(len(ytr), 100_000)
    info["train_ler"] = ler(train.predict(m, Xtr[:n]), ytr[:n])[0]
    info["val_ler"] = ler(train.predict(m, Xva), yva)[0]
    info["n_params"] = models.n_params(m)
    torch.save({"kind": kind, "params": params, "state": m.state_dict(), "info": info}, path)


def load_torch(ctx, kind, d, tag):
    ckpt = torch.load(ctx.model_path(kind, d, tag), weights_only=False, map_location="cpu")
    n_det, grid = ctx.grid(d)
    m = models.build(kind, n_det, grid, ckpt["params"])
    m.load_state_dict(ckpt["state"])
    m.to(train.DEVICE).eval()
    return m, ckpt


def stage_data(ctx):
    data.generate(ctx.cfg, ctx.data_dir, log=ctx.log)


def stage_train(ctx):
    cfg = ctx.cfg
    for d in cfg["distances"]:
        for p in cfg["noise"]:
            Xtr, ytr = data.load(ctx.data_dir, d, p, "train")
            Xva, yva = data.load(ctx.data_dir, d, p, "val")
            lr_path = ctx.model_path("logreg", d, ptag(p))
            if not os.path.exists(lr_path) or ctx.force:
                n = min(len(ytr), cfg["logreg"]["max_train"])
                with Timer() as t:
                    lr = decoders.LogReg(C=cfg["logreg"]["C"]).fit(Xtr[:n], ytr[:n])
                joblib.dump(lr, lr_path)
                ctx.log(f"    logreg d={d} {ptag(p)} val_LER={ler(lr.predict(Xva), yva)[0]:.4f} ({t.s:.0f}s)")
            for kind in cfg["models"]:
                train_torch(ctx, kind, d, ptag(p), Xtr, ytr, Xva, yva)
        if "aug" in ctx.train_tags():
            Xtr, ytr = data.load_mixture(ctx.data_dir, d, cfg["noise"], "train", per_d(cfg["n_train"], d), cfg["seed"])
            Xva, yva = data.load_mixture(ctx.data_dir, d, cfg["noise"], "val", per_d(cfg["n_val"], d), cfg["seed"] + 1)
            for kind in cfg["models"]:
                train_torch(ctx, kind, d, "aug", Xtr, ytr, Xva, yva)


def stage_capacity(ctx):
    """MLP width sweep at one noise rate: train vs. validation vs. test error (under/overfitting)."""
    cfg, cc = ctx.cfg, ctx.cfg["capacity"]
    rows = []
    for d in cfg["distances"]:
        p = cc["p"]
        Xtr, ytr = data.load(ctx.data_dir, d, p, "train")
        Xva, yva = data.load(ctx.data_dir, d, p, "val")
        Xte, yte = data.load(ctx.data_dir, d, p, "test")
        mwpm_ler = ler(decoders.MWPM(data.make_circuit(d, p)).predict(Xte), yte)[0]
        for h in cc["hidden"]:
            params = {"hidden": h, "depth": cc["depth"], "dropout": cc.get("dropout", 0.0)}
            tag = f"cap_h{h}"
            train_torch(ctx, "mlp", d, tag, Xtr, ytr, Xva, yva, params=params)
            m, ck = load_torch(ctx, "mlp", d, tag)
            te, se = ler(train.predict(m, Xte), yte)
            rows.append({"d": d, "p": p, "hidden": h, "n_params": ck["info"]["n_params"],
                         "train_ler": ck["info"]["train_ler"], "val_ler": ck["info"]["val_ler"],
                         "test_ler": te, "test_se": se, "mwpm_ler": mwpm_ler,
                         "history": ck["info"]["history"]})
    save_json(rows, ctx.metrics_path("capacity"))


def stage_datasize(ctx):
    """Learning curve: test error vs. number of training samples (same model, same p)."""
    cfg, dc = ctx.cfg, ctx.cfg.get("datasize")
    if not dc:
        return
    rows = []
    for d in dc["distances"]:
        p = dc["p"]
        Xtr, ytr = data.load(ctx.data_dir, d, p, "train")
        Xva, yva = data.load(ctx.data_dir, d, p, "val")
        Xte, yte = data.load(ctx.data_dir, d, p, "test")
        mwpm_ler, mwpm_se = ler(decoders.MWPM(data.make_circuit(d, p)).predict(Xte), yte)
        for kind in dc["kinds"]:
            for n in dc["sizes"]:
                n = min(n, len(ytr))
                tag = ptag(p) if n == len(ytr) else f"{ptag(p)}_n{n}"   # full size = main model
                # equal budget of gradient updates: smaller sets get proportionally more epochs
                # (early stopping on validation loss still decides when to stop)
                cap = min(dc.get("max_epochs", 400), int(np.ceil(cfg["train"]["epochs"] * len(ytr) / n)))
                train_torch(ctx, kind, d, tag, Xtr[:n], ytr[:n], Xva, yva, max_epochs=cap)
                m, ck = load_torch(ctx, kind, d, tag)
                te, se = ler(train.predict(m, Xte), yte)
                rows.append({"d": d, "p": p, "kind": KIND_NAME[kind], "n_train": n, "test_ler": te,
                             "epochs_run": ck["info"]["epochs_run"], "converged": ck["info"]["converged"],
                             "test_se": se, "train_ler": ck["info"]["train_ler"],
                             "mwpm_ler": mwpm_ler, "mwpm_se": mwpm_se})
                ctx.log(f"    datasize d={d} {kind} n={n:,}: test LER {te:.4f} (MWPM {mwpm_ler:.4f})")
    save_json(rows, ctx.metrics_path("datasize"))


def stage_tune(ctx):
    """Grid search over learning rate x dropout, selected on validation loss (never the test set)."""
    cfg, tc = ctx.cfg, ctx.cfg.get("tune")
    if not tc:
        return
    out = {"grid": tc["grid"], "rows": [], "best": {}}
    for tgt in tc["targets"]:
        kind, d, p = tgt["kind"], tgt["d"], tc["p"]
        Xtr, ytr = data.load(ctx.data_dir, d, p, "train")
        Xva, yva = data.load(ctx.data_dir, d, p, "val")
        n = min(tgt.get("n", len(ytr)), len(ytr))
        Xtr, ytr = Xtr[:n], ytr[:n]
        base = {k: per_d(v, d) for k, v in cfg[kind].items()}
        rows = []
        for lr in tc["grid"]["lr"]:
            for do in tc["grid"]["dropout"]:
                tag = f"tune_lr{lr:g}_do{do:g}"
                tcfg = dict(cfg["train"], lr=lr, time_budget=tc.get("time_budget"))
                train_torch(ctx, kind, d, tag, Xtr, ytr, Xva, yva, params=dict(base, dropout=do),
                            tcfg=tcfg, max_epochs=tc.get("max_epochs"))
                _, ck = load_torch(ctx, kind, d, tag)
                h = ck["info"]["history"]
                r = {"kind": kind, "d": d, "p": p, "n_train": n, "lr": lr, "dropout": do,
                     "val_loss": min(x["val_loss"] for x in h), "val_ler": ck["info"]["val_ler"],
                     "train_ler": ck["info"]["train_ler"], "epochs_run": ck["info"]["epochs_run"],
                     "converged": ck["info"]["converged"]}
                rows.append(r)
        b = min(rows, key=lambda r: r["val_loss"])
        out["best"][f"{kind}:{d}"] = {"lr": b["lr"], "dropout": b["dropout"]}
        out["rows"] += rows
        ctx.log(f"    tune {kind} d={d}: best lr={b['lr']:g} dropout={b['dropout']:g} "
                f"(val loss {b['val_loss']:.4f}, val LER {b['val_ler']:.4f})")
    path = ctx.metrics_path("tuning")
    if os.path.exists(path):                      # keep earlier tuning results for other targets
        old = load_json(path)
        done = {(t["kind"], t["d"]) for t in tc["targets"]}
        out["rows"] = [r for r in old["rows"] if (r["kind"], r["d"]) not in done] + out["rows"]
        out["best"] = {**old["best"], **out["best"]}
    save_json(out, path)


def stage_seeds(ctx):
    """Re-train with different random seeds to measure run-to-run variation."""
    cfg, sc = ctx.cfg, ctx.cfg.get("seeds")
    if not sc:
        return
    rows = []
    for d in sc["distances"]:
        for p in sc["p"]:
            Xtr, ytr = data.load(ctx.data_dir, d, p, "train")
            Xva, yva = data.load(ctx.data_dir, d, p, "val")
            Xte, yte = data.load(ctx.data_dir, d, p, "test")
            mw, mw_se = ler(decoders.MWPM(data.make_circuit(d, p)).predict(Xte), yte)
            for kind in sc["kinds"]:
                for s in [cfg["seed"]] + sc["seeds"]:
                    tag = ptag(p) if s == cfg["seed"] else f"{ptag(p)}_s{s}"   # seed 0 = main model
                    train_torch(ctx, kind, d, tag, Xtr, ytr, Xva, yva, seed=s)
                    m, ck = load_torch(ctx, kind, d, tag)
                    te, se = ler(train.predict(m, Xte), yte)
                    rows.append({"d": d, "p": p, "kind": KIND_NAME[kind], "seed": s, "test_ler": te,
                                 "test_se": se, "mwpm_ler": mw, "mwpm_se": mw_se})
                vals = [r["test_ler"] for r in rows if r["d"] == d and r["p"] == p and r["kind"] == KIND_NAME[kind]]
                ctx.log(f"    seeds d={d} p={p:g} {kind}: {np.mean(vals):.5f} +/- {np.std(vals, ddof=1):.5f} "
                        f"(MWPM {mw:.5f})")
    save_merged(rows, ctx.metrics_path("seeds"), sc["distances"])


# ----------------------------------------------------------------------------- evaluation

def decoders_for(ctx, d, tag):
    """All decoders trained (or calibrated) at `tag`."""
    out = []
    if tag != "aug":
        p = float(tag[1:])
        out.append(("MWPM", decoders.MWPM(data.make_circuit(d, p))))
        out.append(("LogReg", joblib.load(ctx.model_path("logreg", d, tag))))
    for kind in ctx.cfg["models"]:
        out.append((KIND_NAME[kind], decoders.Torch(load_torch(ctx, kind, d, tag)[0], KIND_NAME[kind])))
    return out


def stage_eval(ctx):
    """Every decoder (trained at each tag) on every test noise rate.

    train == test gives the matched error-rate curves; train != test is the noise-drift test.
    MWPM's 'train' tag = the noise rate its edge weights were calibrated for.
    """
    cfg = ctx.cfg
    rows, lat = [], []
    for d in cfg["distances"]:
        tests = {p: data.load(ctx.data_dir, d, p, "test") for p in cfg["noise"]}
        for p, (X, y) in tests.items():
            e, se = ler(decoders.Trivial().predict(X), y)
            rows.append({"d": d, "decoder": "Always-0", "train": "-", "test_p": p, "ler": e, "se": se})
        for tag in ctx.train_tags():
            for name, dec in decoders_for(ctx, d, tag):
                for p, (X, y) in tests.items():
                    with Timer() as t:
                        pred = dec.predict(X)
                    e, se = ler(pred, y)
                    rows.append({"d": d, "decoder": name, "train": tag, "test_p": p, "ler": e, "se": se})
                    if tag == ptag(p) or tag == "aug":
                        lat.append({"d": d, "decoder": name, "train": tag, "test_p": p,
                                    "us_per_shot": 1e6 * t.s / len(y)})
        ctx.log(f"    eval d={d}: {len(rows)} rows so far")
    save_merged(rows, ctx.metrics_path("eval"), cfg["distances"])
    save_merged(lat, ctx.metrics_path("latency"), cfg["distances"])


def stage_attack(ctx):
    cfg, ac = ctx.cfg, ctx.cfg["attack"]
    p, n, K = ac["p"], ac["n_samples"], ac["k_max"]
    rows = []

    def rec(d, attack, decoder, tag, k, X, y, pred):
        e, se = ler(pred, y)
        rows.append({"d": d, "attack": attack, "decoder": decoder, "train": tag, "k": k, "ler": e, "se": se})

    for d in cfg["distances"]:
        c = data.make_circuit(d, p)
        D, L, _ = attacks.fault_mechanisms(c)
        Xte, yte = data.load(ctx.data_dir, d, p, "test")
        X, y = Xte[:n], yte[:n]
        mwpm = decoders.MWPM(c)
        neural = [(KIND_NAME[k], tag, load_torch(ctx, k, d, tag)[0])
                  for k in cfg["models"] for tag in (ptag(p), "aug") if tag in ctx.train_tags()]
        ctx.log(f"    attack d={d}: {len(L)} fault mechanisms, {n} samples, k<= {K}")

        # 1) random extra faults (same faults for every decoder)
        rnd = attacks.random_faults(X, y, D, L, K, cfg["seed"])
        lr = joblib.load(ctx.model_path("logreg", d, ptag(p)))
        for k, (Xk, yk) in enumerate(rnd):
            rec(d, "random", "MWPM", ptag(p), k, Xk, yk, mwpm.predict(Xk))
            rec(d, "random", "LogReg", ptag(p), k, Xk, yk, lr.predict(Xk))
            for name, tag, m in neural:
                rec(d, "random", name, tag, k, Xk, yk, train.predict(m, Xk))

        # 2) white-box greedy attack on each neural decoder, then the same inputs fed to MWPM
        for name, tag, m in neural:
            with Timer() as t:
                adv = attacks.greedy_whitebox(m, X, y, D, L, K, chunk=ac.get("chunk", 16))
            for k, (Xk, yk) in enumerate(adv):
                rec(d, "whitebox", name, tag, k, Xk, yk, train.predict(m, Xk))
                rec(d, f"transfer:{name}-{tag}", "MWPM", ptag(p), k, Xk, yk, mwpm.predict(Xk))
            ctx.log(f"      whitebox {name} {tag}: LER k=0..{K} = "
                    + " ".join(f"{r['ler']:.3f}" for r in rows[-2 * (K + 1)::2]) + f" ({t.s:.0f}s)")

        # 3) exhaustive single-fault attack on MWPM
        with Timer() as t:
            Xa, ya = attacks.mwpm_single_fault_search(mwpm, X, y, D, L)
        rec(d, "whitebox", "MWPM", ptag(p), 0, X, y, mwpm.predict(X))
        rec(d, "whitebox", "MWPM", ptag(p), 1, Xa, ya, mwpm.predict(Xa))
        ctx.log(f"      whitebox MWPM (exhaustive k=1): LER {rows[-2]['ler']:.3f} -> {rows[-1]['ler']:.3f} ({t.s:.0f}s)")
    save_merged(rows, ctx.metrics_path("attack"), cfg["distances"])
