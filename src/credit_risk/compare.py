"""Is model A really better than model B, or is it fold-to-fold noise?"""

from __future__ import annotations

import numpy as np
from scipy.stats import t


def paired_interval(a, b, test_share: float, confidence: float = 0.95) -> dict[str, float]:
    """Mean of (a - b) over matching CV folds, with a Nadeau-Bengio corrected confidence interval.

    CV folds share most of their training rows, so they are not independent and an ordinary t-test
    is over-confident. The correction adds test_size / train_size to the usual 1/n variance factor.
    """
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    std_error = np.sqrt((1 / n + test_share / (1 - test_share)) * diff.var(ddof=1))
    margin = t.ppf((1 + confidence) / 2, n - 1) * std_error
    mean = diff.mean()
    return {"mean": float(mean), "low": float(mean - margin), "high": float(mean + margin)}


def format_interval(gain: dict[str, float]) -> str:
    verdict = "better" if gain["low"] > 0 else "worse" if gain["high"] < 0 else "no clear difference"
    return f"{gain['mean']:+.3f} [{gain['low']:+.3f}, {gain['high']:+.3f}] | {verdict}"
