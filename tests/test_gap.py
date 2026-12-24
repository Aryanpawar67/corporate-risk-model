import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from credit_risk.gap import held_out_predictions, nested_cv, resplit_scores


def test_nested_cv_and_resplits_score_held_out_rows():
    X, y = make_classification(n_samples=400, n_features=5, weights=[0.8], random_state=0)
    X, noise_y = pd.DataFrame(X), pd.Series(np.random.default_rng(0).permutation(y))
    model, space = LogisticRegression(), {"C": loguniform(0.01, 10)}
    real = nested_cv(model, space, X, pd.Series(y), n_candidates=3, n_jobs=1)
    assert len(real) == 5 and np.mean(real) > 0.6
    assert np.mean(nested_cv(model, space, X, noise_y, n_candidates=3, n_jobs=1)) < 0.35  # shuffled labels: no skill
    assert len(resplit_scores(model, X, pd.Series(y), n_splits=4, n_jobs=1)) == 4


def test_held_out_predictions_cover_only_scored_rows():
    X, y = make_classification(n_samples=200, n_features=5, random_state=0)
    models = {"logistic_regression": LogisticRegression(), "other": LogisticRegression(C=0.1)}
    runs = held_out_predictions(models, pd.DataFrame(X), pd.Series(y), n_splits=3, n_jobs=1)
    for rows, probs in runs:
        assert len(rows) == len(set(rows)) == 40
        np.testing.assert_array_equal(probs["soft_vote"], probs["other"])  # logistic regression is not in the vote
