"""Syndrome dataset generation with Stim (rotated surface code, circuit-level noise)."""
import os

import numpy as np
import stim

from .utils import per_d, ptag

SPLITS = ("train", "val", "test")


def make_circuit(d, p, rounds=None):
    """Rotated surface-code Z-memory experiment with uniform circuit-level depolarizing noise."""
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=rounds or d,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def sample(circuit, n, seed):
    """Returns (X, y): X = detection events (n, n_det) uint8, y = logical flip (n,) uint8."""
    sampler = circuit.compile_detector_sampler(seed=seed)
    X, obs = sampler.sample(n, separate_observables=True)
    return X.astype(np.uint8), obs[:, 0].astype(np.uint8)


def detector_grid(circuit):
    """Map each detector to a cell of a dense (T, H, W) grid from Stim's (x, y, t) coordinates.

    Returns (idx, shape) with idx[i] = (t, y, x) grid indices of detector i.
    """
    coords = circuit.get_detector_coordinates()
    xs = sorted({c[0] for c in coords.values()})
    ys = sorted({c[1] for c in coords.values()})
    ts = sorted({c[2] for c in coords.values()})
    idx = np.array(
        [[ts.index(coords[i][2]), ys.index(coords[i][1]), xs.index(coords[i][0])]
         for i in range(circuit.num_detectors)],
        dtype=np.int64,
    )
    return idx, (len(ts), len(ys), len(xs))


def data_path(data_dir, d, p, split):
    return os.path.join(data_dir, f"d{d}_{ptag(p)}_{split}.npz")


def _seed(base, d, p, split):
    return (base * 1_000_003 + d * 10_007 + int(round(p * 1e6)) * 13 + SPLITS.index(split)) % (2**63)


def generate(cfg, data_dir, log=print):
    os.makedirs(data_dir, exist_ok=True)
    for d in cfg["distances"]:
        sizes = {s: per_d(cfg[f"n_{s}"], d) for s in SPLITS}
        for p in cfg["noise"]:
            c = make_circuit(d, p)
            for split in SPLITS:
                path = data_path(data_dir, d, p, split)
                if os.path.exists(path):
                    try:
                        with np.load(path) as z:
                            if len(z["y"]) == sizes[split]:
                                continue
                    except Exception:
                        pass  # truncated/corrupt cache file: regenerate
                X, y = sample(c, sizes[split], _seed(cfg["seed"], d, p, split))
                tmp = path[:-4] + ".tmp.npz"
                np.savez_compressed(tmp, X=X, y=y)
                os.replace(tmp, path)  # atomic: an interrupted run never leaves a half-written file
                log(f"  data d={d} p={p:g} {split}: n={len(y):,} dets={X.shape[1]} "
                    f"logical-flip rate={y.mean():.4f}")


def load(data_dir, d, p, split):
    with np.load(data_path(data_dir, d, p, split)) as z:
        return z["X"], z["y"]


def load_mixture(data_dir, d, noise, split, n_total, seed):
    """Equal-share mixture of several noise rates (for noise-augmented training)."""
    rng = np.random.default_rng(seed)
    per = n_total // len(noise)
    Xs, ys = [], []
    for p in noise:
        X, y = load(data_dir, d, p, split)
        sel = rng.choice(len(y), size=min(per, len(y)), replace=False)
        Xs.append(X[sel])
        ys.append(y[sel])
    X, y = np.concatenate(Xs), np.concatenate(ys)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]
