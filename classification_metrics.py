"""Standard classification reporting for the trained decoders (test sets, p = 0.005).

    python classification_metrics.py

Writes results/final/metrics/classification.json with, per (distance, decoder):
accuracy, error rate, precision, recall, F1, ROC-AUC, PR-AUC (average precision), confusion
matrix, and down-sampled ROC / precision-recall curves. MWPM gives hard labels only, so it is a
single operating point (no curve, no AUC).
"""
import os

import joblib
import numpy as np
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

from qecml import data, decoders, models, train
from qecml.utils import save_json

ROOT = os.path.dirname(os.path.abspath(__file__))
P = 0.005
# distance -> (run whose models to use, run whose data to use)
SETUP = {3: "final", 5: "final"}


def load_net(run, kind, d, c):
    ck = torch.load(os.path.join(ROOT, "results", run, "models", f"{kind}_d{d}_p{P:g}.pt"),
                    weights_only=False, map_location="cpu")
    m = models.build(kind, c.num_detectors, data.detector_grid(c), ck["params"])
    m.load_state_dict(ck["state"])
    return m.to(train.DEVICE).eval()


def thin(x, y, k=120):
    idx = np.unique(np.linspace(0, len(x) - 1, k).astype(int))
    return [round(float(v), 5) for v in np.asarray(x)[idx]], [round(float(v), 5) for v in np.asarray(y)[idx]]


def report(y, pred, score=None):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out = {"n": int(len(y)), "positives": int(y.sum()), "accuracy": float((pred == y).mean()),
           "error": float((pred != y).mean()), "precision": float(prec), "recall": float(rec),
           "f1": float(2 * prec * rec / (prec + rec)) if prec + rec else 0.0,
           "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
           "fpr_point": float(fp / (fp + tn)), "tpr_point": float(rec)}
    if score is not None:
        out["roc_auc"] = float(roc_auc_score(y, score))
        out["pr_auc"] = float(average_precision_score(y, score))
        fpr, tpr, _ = roc_curve(y, score)
        pr, rc, _ = precision_recall_curve(y, score)
        out["roc"] = thin(fpr, tpr)
        out["pr"] = thin(rc[::-1], pr[::-1])
    return out


def main():
    train.set_device("auto")
    res = {"p": P, "setup": {str(k): v for k, v in SETUP.items()}}
    for d, run in SETUP.items():
        c = data.make_circuit(d, P)
        X, y = data.load(os.path.join(ROOT, "data", "final"), d, P, "test")
        rows = {"Always-0": report(y, np.zeros_like(y))}
        lr = joblib.load(os.path.join(ROOT, "results", run, "models", f"logreg_d{d}_p{P:g}.joblib"))
        rows["LogReg"] = report(y, lr.predict(X), lr.clf.predict_proba(X)[:, 1])
        rows["MWPM"] = report(y, decoders.MWPM(c).predict(X))
        for kind in ("mlp", "cnn"):
            z = train.logits(load_net(run, kind, d, c), X)
            rows[kind.upper()] = report(y, (z > 0).astype(np.uint8), z)
        res[str(d)] = rows
        for k, r in rows.items():
            print(f"d={d} {k:8s} acc={r['accuracy']:.4f} err={r['error']:.4f} P={r['precision']:.3f} "
                  f"R={r['recall']:.3f} F1={r['f1']:.3f} AUC={r.get('roc_auc', float('nan')):.4f} "
                  f"AP={r.get('pr_auc', float('nan')):.4f} cm={r['confusion']}")
    save_json(res, os.path.join(ROOT, "results", "final", "metrics", "classification.json"))


if __name__ == "__main__":
    main()
