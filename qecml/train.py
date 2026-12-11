"""Training loop with early stopping on validation loss, plus batched inference (CPU or GPU)."""
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from .utils import ler

DEVICE = torch.device("cpu")


def set_device(name="auto"):
    global DEVICE
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    DEVICE = torch.device(name)
    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return DEVICE


@torch.no_grad()
def logits(model, X, batch=16384):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i:i + batch]).to(DEVICE, non_blocking=True).float()
        out.append(model(xb).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


def predict(model, X):
    return (logits(model, X) > 0).astype(np.uint8)


def fit(model, Xtr, ytr, Xva, yva, tcfg, log=print, tag="", max_epochs=None):
    """Adam + BCE. Keeps the weights with the best validation loss (early stopping).

    tcfg: epochs (cap), batch, lr, weight_decay, patience (early stop), lr_patience/lr_factor
    (ReduceLROnPlateau on validation loss), pos_weight. A run is "converged" when early stopping
    fired rather than the epoch cap.
    pos_weight > 1 up-weights the rare "logical error" class; 1.0 keeps the loss calibrated,
    which is what minimises logical error rate at threshold 0.5.
    """
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=tcfg.get("lr_factor", 0.5), patience=tcfg.get("lr_patience", 1),
        threshold=1e-3, min_lr=tcfg.get("min_lr", 1e-5))
    cap = max_epochs or tcfg["epochs"]
    pw = torch.tensor(float(tcfg.get("pos_weight", 1.0)), device=DEVICE)
    Xt = torch.as_tensor(Xtr).to(DEVICE)                       # uint8 on device
    yt = torch.as_tensor(ytr, dtype=torch.float32).to(DEVICE)
    yva_t = torch.as_tensor(yva, dtype=torch.float32)
    best, best_state, bad, hist = float("inf"), None, 0, []
    t0 = time.perf_counter()
    converged, timed_out = False, False
    budget = tcfg.get("time_budget")                          # seconds; None = no limit
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(tcfg.get("amp")) if DEVICE.type == "cuda" else None
    for ep in range(1, cap + 1):
        model.train()
        perm = torch.randperm(len(yt), device=DEVICE)
        tot = torch.zeros((), device=DEVICE)
        for i in range(0, len(yt), tcfg["batch"]):
            idx = perm[i:i + tcfg["batch"]]
            with torch.autocast("cuda", dtype=amp or torch.float32, enabled=amp is not None):
                z_b = model(Xt[idx].float())
            loss = F.binary_cross_entropy_with_logits(z_b.float(), yt[idx], pos_weight=pw.to(DEVICE))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.detach() * len(idx)
        z = torch.as_tensor(logits(model, Xva))
        vl = float(F.binary_cross_entropy_with_logits(z, yva_t, pos_weight=pw.cpu()))
        v_ler, _ = ler((z > 0).numpy(), yva)
        hist.append({"epoch": ep, "train_loss": float(tot) / len(yt), "val_loss": vl, "val_ler": v_ler,
                     "lr": opt.param_groups[0]["lr"]})
        sched.step(vl)
        if vl < best * (1 - 1e-4):
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if bad >= tcfg["patience"]:
            converged = True
            break
        if budget and time.perf_counter() - t0 > budget:
            timed_out = True
            break
    model.load_state_dict(best_state)
    secs = time.perf_counter() - t0
    del Xt, yt
    log(f"    {tag} epochs={len(hist)}/{cap} {'converged' if converged else ('TIME CAP' if timed_out else 'HIT CAP')} "
        f"best_val_loss={best:.4f} val_LER={min(h['val_ler'] for h in hist):.4f} ({secs:.0f}s)")
    return {"history": hist, "train_seconds": secs, "epochs_run": len(hist), "converged": converged,
            "epoch_cap": cap, "timed_out": timed_out, "amp": tcfg.get("amp")}
