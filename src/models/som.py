"""Minimal batch self-organizing map (SOM) in numpy.

Batch SOM (Kohonen 2013): at every epoch each prototype becomes the
neighbourhood-weighted mean of the samples, with a Gaussian neighbourhood on
the node grid whose width shrinks from ``sigma0`` to ``sigma_end``. Linear
initialisation along the first two principal components makes the result
deterministic.
"""

from __future__ import annotations

import numpy as np


class BatchSOM:
    def __init__(self, rows: int = 4, cols: int = 5, epochs: int = 40,
                 sigma0: float | None = None, sigma_end: float = 0.6):
        self.rows, self.cols, self.epochs = rows, cols, epochs
        self.sigma0 = sigma0 if sigma0 is not None else max(rows, cols) / 2.0
        self.sigma_end = sigma_end
        r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
        self.grid = np.column_stack([r.ravel(), c.ravel()]).astype(float)  # (m, 2)
        self._d2 = ((self.grid[:, None, :] - self.grid[None, :, :]) ** 2).sum(-1)

    def _init(self, X):
        mu = X.mean(axis=0)
        u, s, vt = np.linalg.svd(X - mu, full_matrices=False)
        sd = s[:2] / np.sqrt(X.shape[0])
        a = np.linspace(-2, 2, self.rows)[:, None] * sd[0] * vt[0]
        b = np.linspace(-2, 2, self.cols)[:, None] * sd[1] * vt[1]
        return (mu + a[:, None, :] + b[None, :, :]).reshape(-1, X.shape[1])

    def bmu(self, X, k: int = 1):
        d = ((X[:, None, :] - self.weights_[None, :, :]) ** 2).sum(-1)
        idx = np.argsort(d, axis=1)[:, :k]
        return (idx[:, 0], idx) if k > 1 else idx[:, 0]

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        W = self._init(X)
        self.weights_ = W
        for e in range(self.epochs):
            sigma = self.sigma0 * (self.sigma_end / self.sigma0) ** (e / max(self.epochs - 1, 1))
            h = np.exp(-self._d2 / (2 * sigma ** 2))  # (m, m)
            b = self.bmu(X)
            H = h[b]  # (n, m)
            den = H.sum(axis=0)
            W = (H.T @ X) / np.where(den > 0, den, 1)[:, None]
            W[den == 0] = self.weights_[den == 0]
            self.weights_ = W
        self.labels_ = self.bmu(X)
        return self

    def quantization_error(self, X):
        b = self.bmu(X)
        return float(np.mean(np.linalg.norm(X - self.weights_[b], axis=1)))

    def topographic_error(self, X):
        """Fraction of samples whose 1st and 2nd best nodes are not grid neighbours."""
        _, idx = self.bmu(X, k=2)
        d = np.abs(self.grid[idx[:, 0]] - self.grid[idx[:, 1]]).max(axis=1)
        return float(np.mean(d > 1))
