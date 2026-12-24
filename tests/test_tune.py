import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification

from credit_risk.models import SEARCH_SPACES, make_candidates
from credit_risk.tune import paired_gain, tune


@pytest.fixture(scope="module")
def Xy():
    X, y = make_classification(n_samples=300, n_features=6, weights=[0.8], class_sep=2, random_state=0)
    X[::9, 0] = np.nan
    return pd.DataFrame(X, columns=[f"Attr{i}" for i in range(6)]), pd.Series(y)


SMALL = {"lightgbm": {"n_estimators": 10}, "xgboost": {"n_estimators": 10}, "catboost": {"iterations": 10}}


@pytest.mark.parametrize("name", list(make_candidates()))
def test_every_model_handles_missing_values_and_is_reproducible(name, Xy):
    X, y = Xy
    model = make_candidates()[name].set_params(**SMALL.get(name, {}))
    first = clone(model).fit(X, y).predict_proba(X)[:, 1]
    second = clone(model).fit(X, y).predict_proba(X)[:, 1]
    np.testing.assert_array_equal(first, second)
    assert first[y == 1].mean() > first[y == 0].mean()


@pytest.mark.parametrize("name", list(make_candidates()))
def test_search_space_names_are_real_settings(name):
    make_candidates()[name].set_params(**{k: v.rvs(random_state=0) for k, v in SEARCH_SPACES[name].items()})


def test_tune_is_reproducible_and_json_safe(Xy):
    model = make_candidates()["logistic_regression"]
    a, b = (tune("logistic_regression", model, *Xy, n_candidates=3, n_jobs=1) for _ in range(2))
    assert a == b
    json.dumps(a)


def test_paired_gain():
    gain = paired_gain(pd.DataFrame({"pr_auc": [0.5, 0.7]}), pd.DataFrame({"pr_auc": [0.4, 0.8]}))
    assert gain["mean"] == pytest.approx(0) and gain["folds_won"] == 1
