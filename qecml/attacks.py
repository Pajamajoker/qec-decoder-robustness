"""Adversarial syndrome perturbations built from *physical* fault mechanisms.

Every attack step inserts one extra fault from the circuit's detector error model (DEM).
A fault flips a fixed set of detectors and possibly the logical observable, so

    X' = X xor D[e],   y' = y xor L[e]

Attacked syndromes are therefore always ones real faults can produce, and the ground-truth
label is updated consistently. Budget k = number of inserted faults.
"""
import numpy as np
import torch
import torch.nn.functional as F


def fault_mechanisms(circuit):
    """Returns D (M, n_det) uint8, L (M,) uint8, P (M,) float: every single fault in the DEM."""
    dem = circuit.detector_error_model(decompose_errors=False)
    n_det = circuit.num_detectors
    D, L, P = [], [], []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dets, obs = set(), 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= 1
        row = np.zeros(n_det, dtype=np.uint8)
        row[list(dets)] = 1
        D.append(row)
        L.append(obs)
        P.append(inst.args_copy()[0])
    return np.array(D), np.array(L, dtype=np.uint8), np.array(P)


def random_faults(X, y, D, L, k_max, seed):
    """Baseline: insert k uniformly random faults. Returns [(X_k, y_k) for k = 0..k_max]."""
    rng = np.random.default_rng(seed)
    Xc, yc, out = X.copy(), y.copy(), [(X.copy(), y.copy())]
    for _ in range(k_max):
        e = rng.integers(len(L), size=len(y))
        Xc ^= D[e]
        yc ^= L[e]
        out.append((Xc.copy(), yc.copy()))
    return out


@torch.no_grad()
def greedy_whitebox(model, X, y, D, L, k_max, chunk=16):
    """White-box greedy attack on a torch decoder.

    At each step, for every sample, try all M single faults and keep the one that maximises
    the decoder's loss against the (updated) true label. Exact search for k=1, greedy beyond.
    Returns [(X_k, y_k) for k = 0..k_max].
    """
    model.eval()
    dev = next(model.parameters()).device
    Dt = torch.as_tensor(D, dtype=torch.float32, device=dev)
    Lt = torch.as_tensor(L, dtype=torch.float32, device=dev)
    M, n_det = Dt.shape
    Xc, yc, out = X.copy(), y.copy(), [(X.copy(), y.copy())]
    for _ in range(k_max):
        best = np.empty(len(yc), dtype=np.int64)
        for i in range(0, len(yc), chunk):
            xb = torch.as_tensor(Xc[i:i + chunk], dtype=torch.float32, device=dev)
            yb = torch.as_tensor(yc[i:i + chunk], dtype=torch.float32, device=dev)
            B = len(xb)
            cand = (xb[:, None, :] - Dt[None]).abs()            # xor on {0,1}
            ycand = (yb[:, None] - Lt[None]).abs()
            z = model(cand.reshape(B * M, n_det)).view(B, M)
            loss = F.binary_cross_entropy_with_logits(z, ycand, reduction="none")
            best[i:i + B] = loss.argmax(1).cpu().numpy()
        Xc ^= D[best]
        yc ^= L[best]
        out.append((Xc.copy(), yc.copy()))
    return out


def mwpm_single_fault_search(mwpm, X, y, D, L):
    """Exhaustive k=1 attack on MWPM: does ANY single extra fault make matching fail?

    Returns the attacked (X, y) using a failing fault where one exists (else the original).
    """
    Xa, ya = X.copy(), y.copy()
    for i in range(len(y)):
        cand = X[i][None, :] ^ D
        fail = mwpm.predict(cand) != (y[i] ^ L)
        if fail.any():
            e = int(np.flatnonzero(fail)[0])
            Xa[i], ya[i] = cand[e], y[i] ^ L[e]
    return Xa, ya
