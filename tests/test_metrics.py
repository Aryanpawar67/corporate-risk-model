import numpy as np

from credit_risk.metrics import best_threshold, report


def test_accuracy_is_shown_against_majority_baseline():
    y = np.array([0] * 90 + [1] * 10)
    always_good = np.zeros(100)  # predicts "low risk" for everyone
    r = report(y, always_good)
    assert r["accuracy"] == 0.9 == r["accuracy_majority_baseline"]  # 90% accuracy, zero skill
    assert r["recall"] == 0.0


def test_perfect_model_scores():
    y = np.array([0, 0, 1, 1])
    r = report(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert r["pr_auc"] == 1.0 and r["roc_auc"] == 1.0 and r["recall"] == 1.0


def test_threshold_moves_down_when_missed_defaults_are_expensive():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    prob = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    cheap_miss = best_threshold(y, prob, cost_fn=1, cost_fp=1)
    costly_miss = best_threshold(y, prob, cost_fn=10, cost_fp=1)
    assert costly_miss < cheap_miss
