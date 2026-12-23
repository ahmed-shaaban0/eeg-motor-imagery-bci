"""Statistics on per-subject accuracies."""

from __future__ import annotations

import numpy as np
from scipy.stats import binom, wilcoxon


def chance_threshold(n_trials: int, alpha: float = 0.05, p: float = 0.5) -> float:
    """Smallest accuracy that beats chance at level alpha for one subject (binomial test)."""
    return float((binom.ppf(1 - alpha, n_trials, p) + 1) / n_trials)


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def paired_test(a, b) -> tuple[float, float]:
    """Mean difference a - b and two-sided Wilcoxon signed-rank p-value across subjects."""
    a, b = np.asarray(a), np.asarray(b)
    if np.allclose(a, b):
        return 0.0, 1.0
    return float((a - b).mean()), float(wilcoxon(a, b, zero_method="pratt").pvalue)


def bootstrap_ci(values, n_boot=10000, level=0.95, seed=0):
    v = np.asarray(values, float)
    means = np.random.default_rng(seed).choice(v, (n_boot, len(v))).mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(v.mean()), float(lo), float(hi)
