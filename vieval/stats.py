"""Uncertainty for benchmark scores: is a difference between two runs real? Standard library only.

A training round that moves a score by two points on a 500-item benchmark has usually moved it by
noise. These helpers put an interval on every score, test paired differences item by item, and say
in advance how big a change a benchmark can detect.
"""

from __future__ import annotations

import math
import random
from statistics import NormalDist

_Z = NormalDist()


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def bootstrap_ci(values, n: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """(mean, low, high): a percentile bootstrap interval for the mean of per-item scores."""
    values = list(values)
    if not values:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    cut = int(alpha / 2 * n)
    return mean(values), means[cut], means[n - 1 - cut]


def paired(a, b, n: int = 5000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Run B minus run A on the same items: the mean difference, its interval and a two-sided p.

    ``a`` and ``b`` are per-item scores in the same item order. The bootstrap resamples items, so
    it keeps the pairing that makes a paired test far more sensitive than comparing two means.
    """
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("paired() needs the same items in both runs")
    d = [y - x for x, y in zip(a, b, strict=True)]
    if not d:
        return {"n": 0, "diff": float("nan"), "low": float("nan"), "high": float("nan"), "p": float("nan")}
    rng = random.Random(seed)
    k = len(d)
    boots = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    cut = int(alpha / 2 * n)
    lo, hi = boots[cut], boots[n - 1 - cut]
    diff = mean(d)
    if diff == 0:
        p = 1.0
    elif len(set(d)) == 1:
        # Every item moved the same way: the bootstrap has no spread, so use the sign test.
        p = min(1.0, 2 * 0.5**k)
    else:
        # Two-sided p: how often the bootstrap, shifted to a true difference of 0, is as far out
        # as the observed one; (extreme + 1) / (n + 1) never claims more than n resamples show.
        extreme = sum(abs(x - diff) >= abs(diff) - 1e-12 for x in boots)
        p = min(1.0, (extreme + 1) / (n + 1))
        # Nor more than the items that moved can show: an exact sign-flip test on m changed items never
        # gives less than 2 / 2**m (all m one way). On a few items the bootstrap does, since its resamples
        # cannot cross zero when every item moved the same way, by however different amounts.
        moved = sum(abs(x) > 1e-12 for x in d)
        p = max(p, min(1.0, 2 * 0.5**moved))
    return {
        "n": k,
        "diff": diff,
        "low": lo,
        "high": hi,
        "p": p,
        "a_better": sum(x < 0 for x in d),
        "b_better": sum(x > 0 for x in d),
    }


def mcnemar_p(a, b) -> float:
    """Exact two-sided McNemar test for two runs scored right (1) or wrong (0) on the same items."""
    b_only = sum(1 for x, y in zip(a, b, strict=True) if y >= 0.5 > x)
    a_only = sum(1 for x, y in zip(a, b, strict=True) if x >= 0.5 > y)
    k, m = a_only + b_only, min(a_only, b_only)
    if k == 0:
        return 1.0
    tail = sum(math.comb(k, i) for i in range(m + 1)) / 2**k
    return min(1.0, 2 * tail)


def half_width(n: int, p: float = 0.5, alpha: float = 0.05) -> float:
    """Half the width of a normal interval for an accuracy ``p`` on ``n`` items (one run)."""
    if n <= 0:
        return float("nan")
    return _Z.inv_cdf(1 - alpha / 2) * math.sqrt(p * (1 - p) / n)


def detectable(n: int, discordant: float = 0.2, alpha: float = 0.05, power: float = 0.8) -> float:
    """The smallest accuracy change a paired comparison on ``n`` items detects with ``power``.

    ``discordant`` is the share of items on which the two runs disagree (one right, one wrong);
    between two checkpoints of one model it is often 10–25%. Normal approximation to McNemar.
    """
    if n <= 0:
        return float("nan")
    z = _Z.inv_cdf(1 - alpha / 2) + _Z.inv_cdf(power)
    return z * math.sqrt(discordant / n)


def verdict(result: dict, alpha: float = 0.05) -> str:
    """ "better", "worse" or "same" (no evidence of a difference) for a ``paired`` result: the machine
    value metrics and the web API carry. A reader sees ``verdict_words`` of it."""
    if not result.get("n") or result["p"] > alpha:
        return "same"
    return "better" if result["diff"] > 0 else "worse"


VERDICT_WORDS = {"better": "better", "worse": "worse", "same": "no evidence of a change"}


def verdict_words(value: str) -> str:
    """What a verdict says to a reader: "same" is no evidence of a change, however large the points look."""
    return VERDICT_WORDS.get(value, value)
