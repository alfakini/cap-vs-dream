"""The statistics of a comparison: intervals, a paired test and the times. SciPy and NumPy only.

With 10 trials only large gaps are significant, and a trial can flip between identical reruns, so the intervals are
wide on purpose. A comparison pairs the trials of two runs by epoch: the same seed and epoch is the same layout.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest, bootstrap

CONFIDENCE = 0.95
BOOTSTRAPS = 10_000


def wilson(wins: int, n: int):
    """The Wilson score interval of a success rate: an object with ``low`` and ``high``."""
    return binomtest(wins, n).proportion_ci(confidence_level=CONFIDENCE, method="wilson")


def bootstrap_mean(values: Sequence[float], seed: int = 0):
    """The percentile bootstrap interval of a mean, resampling the trials: an object with ``low`` and ``high``.
    Seeded, so a rerun gives the same."""
    return bootstrap(
        (np.asarray(values, dtype=float),),
        np.mean,
        confidence_level=CONFIDENCE,
        n_resamples=BOOTSTRAPS,
        method="percentile",
        random_state=seed,
    ).confidence_interval


@dataclass(frozen=True)
class Paired:
    """Trials of two runs on the same layouts: how many each won alone, and an exact McNemar test (a two-sided
    binomial test of the discordant pairs, which is exact and needs no large sample)."""

    both: int
    only_a: int
    only_b: int
    neither: int
    p: float  # 1.0 when no pair differs

    @property
    def n(self) -> int:
        return self.both + self.only_a + self.only_b + self.neither


MIN_SHARED = 2  # layouts two runs must share to be compared


def compare(a: Mapping[int, bool], b: Mapping[int, bool]) -> tuple[list[int], Paired] | None:
    """Two runs' successes by epoch (the same epoch of the same seed is the same layout): the epochs they share and
    their McNemar test, or None when they share fewer than :data:`MIN_SHARED`."""
    shared = sorted(set(a) & set(b))
    if len(shared) < MIN_SHARED:
        return None
    return shared, mcnemar([a[e] for e in shared], [b[e] for e in shared])


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> Paired:
    """Compare two runs' successes, ``a[i]`` and ``b[i]`` being the same layout."""
    if len(a) != len(b):
        raise ValueError(f"paired runs need the same number of trials, got {len(a)} and {len(b)}")
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    both = sum(x and y for x, y in zip(a, b, strict=True))
    discordant = only_a + only_b
    p = binomtest(only_a, discordant, 0.5).pvalue if discordant else 1.0
    return Paired(both, only_a, only_b, len(a) - both - only_a - only_b, float(p))
