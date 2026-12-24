"""Evaluation for imbalanced credit-risk classifiers.

Accuracy alone hides failure on rare defaults, so every model is reported with
PR-AUC, ROC-AUC, Brier score, and precision/recall at a chosen threshold, next to
the majority-class baseline.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def recall_at_precision(y_true, y_prob, min_precision: float = 0.5) -> float:
    """Best recall while at least min_precision of flagged borrowers are truly high risk (0 if never reached)."""
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    return float(recall[precision >= min_precision].max())  # the curve always ends at precision 1, recall 0


def report(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    """Metrics for one model; y_prob is P(high risk)."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    positive_rate = y_true.mean()
    return {
        "pr_auc": average_precision_score(y_true, y_prob),
        "pr_auc_random": positive_rate,  # PR-AUC of a no-skill model, for context
        "roc_auc": roc_auc_score(y_true, y_prob),
        "recall_at_p50": recall_at_precision(y_true, y_prob, 0.5),
        "brier": brier_score_loss(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "accuracy_majority_baseline": max(positive_rate, 1 - positive_rate),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "threshold": threshold,
    }


def best_threshold(y_true, y_prob, cost_fn: float = 5.0, cost_fp: float = 1.0) -> float:
    """Threshold that minimises expected cost on a VALIDATION set (never the test set).

    cost_fn: cost of missing a default (false negative); cost_fp: cost of declining a good borrower.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    candidates = np.unique(np.concatenate([[0.0, 1.0], y_prob]))
    costs = [
        cost_fn * np.sum((y_prob < t) & (y_true == 1)) + cost_fp * np.sum((y_prob >= t) & (y_true == 0))
        for t in candidates
    ]
    return float(candidates[int(np.argmin(costs))])


def expected_cost(y_true, y_prob, threshold: float, cost_fn: float = 5.0, cost_fp: float = 1.0) -> float:
    """Total cost of the decisions made at one threshold."""
    y_true = np.asarray(y_true)
    flagged = np.asarray(y_prob) >= threshold
    return float(cost_fn * np.sum(~flagged & (y_true == 1)) + cost_fp * np.sum(flagged & (y_true == 0)))


def calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Average gap between predicted and actual rate, over equal-sized groups ordered by score."""
    order = np.argsort(y_prob, kind="stable")
    groups = zip(np.array_split(np.asarray(y_true)[order], n_bins), np.array_split(np.asarray(y_prob)[order], n_bins),
                 strict=True)
    return float(sum(len(t) * abs(t.mean() - p.mean()) for t, p in groups) / len(order))


def paired_interval(a, b, test_share: float, confidence: float = 0.95) -> dict[str, float]:
    """Mean of (a - b) over matching CV folds, with a Nadeau-Bengio corrected confidence interval.

    CV folds share most of their training rows, so they are not independent and an ordinary t-test
    is over-confident. The correction adds test_size / train_size to the usual 1/n variance factor.
    """
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    std_error = np.sqrt((1 / n + test_share / (1 - test_share)) * diff.var(ddof=1))
    margin = student_t.ppf((1 + confidence) / 2, n - 1) * std_error
    mean = diff.mean()
    return {"mean": float(mean), "low": float(mean - margin), "high": float(mean + margin)}


def format_interval(gain: dict[str, float]) -> str:
    verdict = "better" if gain["low"] > 0 else "worse" if gain["high"] < 0 else "no clear difference"
    return f"{gain['mean']:+.3f} [{gain['low']:+.3f}, {gain['high']:+.3f}] | {verdict}"
