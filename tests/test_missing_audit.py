import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from credit_risk.missing_audit import Dataset, audit, hide_blanks


@pytest.fixture
def clean_data():
    X, y = make_classification(n_samples=1500, n_features=5, weights=[0.85], random_state=0)
    return pd.DataFrame(X, columns=list("abcde")), pd.Series(y)


def test_random_blanks_are_not_flagged(clean_data):
    X, y = clean_data
    X = X.mask(np.random.default_rng(1).random(X.shape) < 0.1)
    assert audit(Dataset("random", X, y), n_jobs=1)["verdict"] == "no signal"


def test_complete_data_has_no_signal(clean_data):
    assert audit(Dataset("complete", *clean_data), n_jobs=1)["verdict"] == "no signal"


def test_blanks_that_track_the_outcome_are_flagged_and_can_be_explained(clean_data):
    X, y = clean_data
    planted = pd.Series(np.random.default_rng(1).random(len(y)) < np.where(y == 1, 0.5, 0.05))
    X.loc[planted, "a"] = np.nan
    result = audit(Dataset("planted", X, y), n_jobs=1)
    assert result["verdict"] == "signal, unexplained"
    assert result["best_column"] == "a"
    assert audit(Dataset("planted", X, y, explained={"a": planted}), n_jobs=1)["verdict"] == "signal, explained"


def test_contradictions_count_only_when_they_track_the_outcome(clean_data):
    X, y = clean_data
    rng = np.random.default_rng(2)
    healthy_only = pd.Series((y == 0) & (rng.random(len(y)) < 0.3))
    unrelated = pd.Series(rng.random(len(y)) < 0.3)
    assert audit(Dataset("x", X, y, conflict=healthy_only), n_jobs=1)["verdict"] == "contradictory data"
    assert audit(Dataset("x", X, y, conflict=unrelated), n_jobs=1)["verdict"] == "no signal"


def test_hide_blanks_leaves_no_trace(clean_data):
    X, _ = clean_data
    X.loc[:300, "a"] = np.nan
    hidden = hide_blanks(X)
    assert not hidden.isna().any().any()
    assert hidden["a"].value_counts().max() < 10  # no repeated fill value to split on
    pd.testing.assert_series_equal(hidden.loc[301:, "a"], X.loc[301:, "a"])
