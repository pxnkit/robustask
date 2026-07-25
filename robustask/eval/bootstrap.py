"""Paired bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np


def paired_bootstrap_interval(
    first: np.ndarray,
    second: np.ndarray,
    samples: int = 1000,
    seed: int = 13,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Estimate the mean paired difference ``first - second``."""

    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.shape != second.shape:
        raise ValueError("paired arrays must have the same shape")
    if first.size == 0:
        return 0.0, 0.0, 0.0
    differences = first - second
    rng = np.random.default_rng(seed)
    draw_means = np.empty(samples, dtype=float)
    for index in range(samples):
        indices = rng.integers(0, differences.size, size=differences.size)
        draw_means[index] = float(differences[indices].mean())
    tail = (1.0 - confidence) / 2.0
    return (
        float(differences.mean()),
        float(np.quantile(draw_means, tail)),
        float(np.quantile(draw_means, 1.0 - tail)),
    )
