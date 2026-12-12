"""Small, dependency-free statistics used for confidence tags."""

from __future__ import annotations

import math
import random
import statistics


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n. Well-behaved for small n and p near 0/1."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def quartiles(values: list[float]) -> tuple[float, float, float]:
    """(p25, median, p75). Uses the inclusive method so small samples stay within the data range."""
    if not values:
        raise ValueError("no values")
    if len(values) == 1:
        v = values[0]
        return v, v, v
    q = statistics.quantiles(values, n=4, method="inclusive")
    return q[0], q[1], q[2]


def bootstrap_median_ci(
    values: list[float], iterations: int = 2000, seed: int = 13
) -> tuple[float, float]:
    """95% percentile-bootstrap CI for the median. Seeded, so the same data gives the same CI."""
    if not values:
        raise ValueError("no values")
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    medians = sorted(
        statistics.median(rng.choices(values, k=len(values))) for _ in range(iterations)
    )
    return medians[int(0.025 * iterations)], medians[int(0.975 * iterations) - 1]


def tukey_fences(values: list[float], k: float = 1.5) -> tuple[float, float]:
    p25, _, p75 = quartiles(values)
    iqr = p75 - p25
    return p25 - k * iqr, p75 + k * iqr
