"""Evaluation for imbalanced credit-risk classifiers.

Accuracy alone hides failure on rare defaults, so every model is reported with
PR-AUC, ROC-AUC, Brier score, and precision/recall at a chosen threshold, next to
the majority-class baseline.
"""

from __future__ import annotations

import numpy as np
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
