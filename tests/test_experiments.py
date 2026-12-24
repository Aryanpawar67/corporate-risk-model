import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from sklearn.datasets import make_classification

from credit_risk.ensemble import compare
from credit_risk.imbalance import make_arms
from credit_risk.metrics import paired_interval
from credit_risk.models import make_boosters


@pytest.fixture(scope="module")
def Xy():
    X, y = make_classification(n_samples=300, n_features=6, weights=[0.85], class_sep=2, random_state=0)
    X[::9, 0] = np.nan
    return pd.DataFrame(X, columns=[f"Attr{i}" for i in range(6)]), pd.Series(y)


def small_boosters():
    b = make_boosters()
    b["catboost"].set_params(iterations=10)
    for name in ("lightgbm", "xgboost"):
        b[name].set_params(n_estimators=10)
    return b


def test_smote_resamples_only_when_fitting(Xy, monkeypatch):
    X, y = Xy
    sizes = []
    original = SMOTE.fit_resample

    def spy(self, X_in, y_in, **kwargs):
        sizes.append(len(y_in))
        return original(self, X_in, y_in, **kwargs)

    monkeypatch.setattr(SMOTE, "fit_resample", spy)
    pipeline = make_arms(small_boosters()["lightgbm"], y)["smote"].fit(X[:200], y[:200])
    assert len(pipeline.predict_proba(X[200:])) == 100  # held-out rows are neither added nor dropped
    assert sizes == [200]  # called once, on training rows only


@pytest.mark.parametrize("name", list(make_boosters()))
def test_every_arm_fits_every_booster(name, Xy):
    X, y = Xy
    arms = make_arms(small_boosters()[name], y)
    assert list(arms) == ["neither", "class_weight", "imputed", "smote"]
    for pipeline in arms.values():
        assert pipeline.fit(X, y).predict_proba(X).shape == (300, 2)


def test_ensemble_compares_all_models_on_the_same_folds(Xy):
    results = compare(small_boosters(), *Xy, n_repeats=1, n_jobs=1)
    assert set(results) == {"lightgbm", "xgboost", "catboost", "soft_vote", "stacking"}
    assert {len(folds) for folds in results.values()} == {5}
    assert results["soft_vote"]["pr_auc"].mean() > 0.5


def test_paired_interval_is_wider_than_an_ordinary_t_interval():
    rng = np.random.default_rng(0)
    gain = rng.normal(0.01, 0.02, 15)
    ci = paired_interval(gain, np.zeros(15), test_share=0.2)
    ordinary = 2.145 * gain.std(ddof=1) / np.sqrt(15)
    assert ci["low"] < ci["mean"] < ci["high"]
    assert (ci["high"] - ci["low"]) / 2 > ordinary
