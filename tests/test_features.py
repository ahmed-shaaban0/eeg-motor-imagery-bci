import numpy as np
import pytest

from bci.features import (
    CSP,
    TangentSpace,
    covariances,
    euclidean_alignment,
    expm,
    invsqrtm,
    logm,
    online_alignment,
    riemannian_mean,
    sqrtm,
)
from bci.stats import chance_threshold, holm, paired_test

rng = np.random.default_rng(0)


def random_spd(n, k):
    a = rng.normal(size=(n, k, 3 * k))
    return a @ a.transpose(0, 2, 1) / (3 * k)


def test_matrix_functions_invert_each_other():
    c = random_spd(5, 6)
    np.testing.assert_allclose(expm(logm(c)), c, atol=1e-9)
    np.testing.assert_allclose(sqrtm(c) @ sqrtm(c), c, atol=1e-9)
    np.testing.assert_allclose(invsqrtm(c) @ c @ invsqrtm(c), np.broadcast_to(np.eye(6), c.shape), atol=1e-9)


def test_riemannian_mean_of_commuting_matrices_is_geometric_mean():
    d = rng.uniform(0.5, 3.0, size=(10, 4))
    c = np.stack([np.diag(v) for v in d])
    np.testing.assert_allclose(np.diag(riemannian_mean(c)), np.exp(np.log(d).mean(0)), rtol=1e-6)


def test_riemannian_mean_is_affine_invariant():
    c, w = random_spd(12, 5), rng.normal(size=(5, 5))
    np.testing.assert_allclose(riemannian_mean(w @ c @ w.T), w @ riemannian_mean(c) @ w.T, rtol=1e-5, atol=1e-7)


def test_tangent_vectors_are_centred_and_preserve_norm():
    c = random_spd(20, 5)
    ts = TangentSpace().fit(c)
    f = ts.transform(c)
    assert f.shape == (20, 15)
    np.testing.assert_allclose(f.mean(0), 0, atol=1e-6)
    full = logm(ts.isqrt_ @ c @ ts.isqrt_)
    np.testing.assert_allclose(np.linalg.norm(f, axis=1), np.linalg.norm(full, axis=(1, 2)), rtol=1e-9)


def two_class_eeg(n=80, ch=8, t=400):
    """Class 0 has a strong source on one mixing direction, class 1 on another."""
    mix = rng.normal(size=(ch, ch))
    y = np.arange(n) % 2
    s = rng.normal(size=(n, ch, t))
    s[y == 0, 0] *= 3
    s[y == 1, 1] *= 3
    return (mix @ s).astype(np.float32), y


def test_csp_recovers_discriminative_sources():
    x, y = two_class_eeg()
    csp = CSP(n_pairs=1)
    f = csp.fit_transform(covariances(x), y)
    pred = (f[:, 0] > f[:, 1]).astype(int)  # filter 0 favours class 1
    assert (pred == y).mean() > 0.95


def test_covariances_are_positive_definite_even_when_rank_deficient():
    x = rng.normal(size=(3, 6, 200))
    x -= x.mean(1, keepdims=True)  # average reference: rank 5
    assert np.linalg.eigvalsh(covariances(x)).min() > 0


def test_euclidean_alignment_whitens_the_mean_covariance():
    x, _ = two_class_eeg()
    aligned = euclidean_alignment(x, shrinkage=0)
    np.testing.assert_allclose(covariances(aligned, shrinkage=0).mean(0), np.eye(8), atol=1e-3)


def test_online_alignment_is_causal():
    x, _ = two_class_eeg(n=20)
    full = online_alignment(x)
    changed = x.copy()
    changed[10:] *= 5
    np.testing.assert_allclose(online_alignment(changed)[:10], full[:10], rtol=1e-5)


def test_statistics():
    assert chance_threshold(45) == pytest.approx(29 / 45)
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert paired_test([0.5, 0.6], [0.5, 0.6]) == (0.0, 1.0)
