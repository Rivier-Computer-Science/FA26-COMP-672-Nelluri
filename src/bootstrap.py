"""Uncertainty estimates by bootstrap over job descriptions (the resampling unit).

What this captures: how much the mean metric would vary with a different sample of job
descriptions drawn from the same population. What it does NOT capture: labeling noise
(reported separately with inter-annotator agreement) or model randomness (none: the
pretrained encoder is deterministic at inference).

Paired: both systems are evaluated on the SAME resampled queries, so query difficulty
cancels out and the interval is on the per-query difference.
"""
from __future__ import annotations

import numpy as np


def mean_ci(values, n_samples: int = 10000, seed: int = 0, level: float = 0.95):
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_samples, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(x.mean()), float(lo), float(hi)


def paired_bootstrap(baseline, proposed, n_samples: int = 10000, seed: int = 0, level: float = 0.95) -> dict:
    a, b = np.asarray(baseline, dtype=float), np.asarray(proposed, dtype=float)
    keep = ~(np.isnan(a) | np.isnan(b))
    diff = b[keep] - a[keep]
    n = len(diff)
    if n == 0:
        return {"n_queries": 0, "mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, n, size=(n_samples, n))].mean(axis=1)
    lo, hi = np.percentile(boot, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    # two-sided p-value: bootstrap distribution shifted to the null (mean diff = 0)
    shifted = boot - diff.mean()
    p = float(np.mean(np.abs(shifted) >= abs(diff.mean())))
    return {
        "n_queries": n,
        "mean_diff": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": p,
        "wins": int((diff > 0).sum()),
        "ties": int((diff == 0).sum()),
        "losses": int((diff < 0).sum()),
    }
