"""Uniform `predict(X) -> uint8 labels` wrappers for every decoder."""
import numpy as np
import pymatching
from sklearn.linear_model import LogisticRegression

from . import train


class MWPM:
    """Minimum-weight perfect matching, with edge weights from the circuit's noise model."""

    name = "MWPM"

    def __init__(self, circuit):
        dem = circuit.detector_error_model(decompose_errors=True)
        self.m = pymatching.Matching.from_detector_error_model(dem)

    def predict(self, X):
        return self.m.decode_batch(X)[:, 0].astype(np.uint8)


class Trivial:
    """Always predicts 'no logical error' (majority class). Its error rate = class prior."""

    name = "Always-0"

    def predict(self, X):
        return np.zeros(len(X), dtype=np.uint8)


class LogReg:
    name = "LogReg"

    def __init__(self, C=1.0, max_iter=1000):
        self.clf = LogisticRegression(C=C, max_iter=max_iter)

    def fit(self, X, y):
        self.clf.fit(X, y)
        return self

    def predict(self, X):
        return self.clf.predict(X).astype(np.uint8)


class Torch:
    def __init__(self, model, name):
        self.model, self.name = model, name

    def predict(self, X):
        return train.predict(self.model, X)
