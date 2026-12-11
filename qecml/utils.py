"""Small shared helpers: seeding, metrics, JSON I/O, config access."""
import json
import os
import random
import time

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def ptag(p):
    return f"p{p:g}"


def per_d(value, d):
    """Config values may be a scalar or a dict keyed by distance ("3", "5", ...)."""
    if isinstance(value, dict):
        return value[str(d)]
    return value


def ler(pred, y):
    """Logical error rate and its binomial standard error."""
    pred = np.asarray(pred).astype(bool)
    y = np.asarray(y).astype(bool)
    n = len(y)
    e = float((pred != y).mean())
    se = float(np.sqrt(max(e * (1 - e), 1.0 / n) / n))
    return e, se


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t0
