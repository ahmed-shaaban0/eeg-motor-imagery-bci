"""Covariance-based EEG features written from scratch: CSP, Riemannian tangent space, Euclidean alignment."""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh


def covariances(x: np.ndarray, shrinkage: float = 0.05) -> np.ndarray:
    """Spatial covariance of every trial, shrunk toward a scaled identity so it is always positive definite.

    Shrinkage matters here: EEGMMIDB is average-referenced for some subjects, which makes raw covariances singular.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(-1, keepdims=True)
    c = x @ x.transpose(0, 2, 1) / (x.shape[-1] - 1)
    n = c.shape[1]
    mu = np.trace(c, axis1=1, axis2=2)[:, None, None] / n
    return (1 - shrinkage) * c + shrinkage * mu * np.eye(n)


def _spd_apply(c: np.ndarray, fn) -> np.ndarray:
    """Apply a scalar function to the eigenvalues of symmetric matrices [..., n, n]."""
    w, v = np.linalg.eigh(c)
    return (v * fn(w)[..., None, :]) @ np.swapaxes(v, -1, -2)


def sqrtm(c):
    return _spd_apply(c, np.sqrt)


def invsqrtm(c):
    return _spd_apply(c, lambda w: 1 / np.sqrt(w))


def logm(c):
    return _spd_apply(c, np.log)


def expm(c):
    return _spd_apply(c, np.exp)


def riemannian_mean(c: np.ndarray, tol: float = 1e-7, max_iter: int = 50) -> np.ndarray:
    """Karcher mean under the affine-invariant metric (fixed-point iteration)."""
    m = c.mean(0)
    for _ in range(max_iter):
        s, si = sqrtm(m), invsqrtm(m)
        t = logm(si @ c @ si).mean(0)
        m = s @ expm(t) @ s
        if np.linalg.norm(t) < tol:
            break
    return m


class TangentSpace:
    """Project covariances to the tangent space at their Riemannian mean (Barachant et al., 2012)."""

    def fit(self, c, y=None):
        self.isqrt_ = invsqrtm(riemannian_mean(c))
        return self

    def transform(self, c):
        t = logm(self.isqrt_ @ c @ self.isqrt_)
        i, j = np.triu_indices(c.shape[1])
        return t[:, i, j] * np.where(i == j, 1.0, np.sqrt(2.0))

    def fit_transform(self, c, y=None):
        return self.fit(c).transform(c)


class CSP:
    """Common Spatial Patterns for two classes. Features are normalised log-variances."""

    def __init__(self, n_pairs: int = 3):
        self.n_pairs = n_pairs

    def fit(self, c, y):
        # trace-normalise so high-amplitude trials do not dominate the class averages
        c = c / np.trace(c, axis1=1, axis2=2)[:, None, None]
        c0, c1 = c[y == 0].mean(0), c[y == 1].mean(0)
        w, v = eigh(c0, c0 + c1)  # ascending: first filters favour class 1, last favour class 0
        pick = np.r_[np.arange(self.n_pairs), np.arange(len(w) - self.n_pairs, len(w))]
        self.filters_ = v[:, pick].T
        self.patterns_ = np.linalg.inv(v)[pick]
        self.eigenvalues_ = w[pick]
        return self

    def transform(self, c):
        var = np.einsum("fi,nij,fj->nf", self.filters_, c, self.filters_)
        return np.log(var / var.sum(1, keepdims=True))

    def fit_transform(self, c, y):
        return self.fit(c, y).transform(c)


def euclidean_alignment(x: np.ndarray, shrinkage: float = 0.05) -> np.ndarray:
    """Whiten one subject's trials by that subject's mean covariance (He & Wu, 2020). Uses no labels."""
    r = invsqrtm(covariances(x, shrinkage).mean(0))
    return (r @ x).astype(np.float32)


def online_alignment(x: np.ndarray, warmup: int = 1) -> np.ndarray:
    """Causal version for live use: trial t is whitened by the running mean covariance of trials 0..t."""
    c = covariances(x)
    running = np.cumsum(c, 0) / np.arange(1, len(c) + 1)[:, None, None]
    ref = running.copy()
    ref[:warmup] = running[warmup - 1]
    return (invsqrtm(ref) @ x).astype(np.float32)
