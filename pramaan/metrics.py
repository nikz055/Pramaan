"""Retrieval metrics with bootstrap confidence intervals."""
from __future__ import annotations

import random


def recall_at(ranked: list[str], gold: str, k: int) -> float:
    return 1.0 if gold in ranked[:k] else 0.0


def reciprocal_rank(ranked: list[str], gold: str) -> float:
    try:
        return 1.0 / (ranked.index(gold) + 1)
    except ValueError:
        return 0.0


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI of the mean, resampling questions."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(n))
    lo = means[int(alpha / 2 * n)]
    hi = means[int((1 - alpha / 2) * n) - 1]
    return (lo, hi)


def paired_bootstrap_diff(a: list[float], b: list[float], n: int = 2000, seed: int = 0):
    """Mean of (a - b) over the same questions, with a 95% percentile CI."""
    assert len(a) == len(b)
    diffs = [x - y for x, y in zip(a, b)]
    return mean(diffs), bootstrap_ci(diffs, n=n, seed=seed)
