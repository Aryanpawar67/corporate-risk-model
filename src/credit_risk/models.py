"""The gradient-boosting models and the settings searched for each."""

from __future__ import annotations

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from xgboost import XGBClassifier

from credit_risk.baseline import make_models
from credit_risk.data import SEED


def make_boosters(seed: int = SEED) -> dict:
    """Untuned models. One thread each, because the CV folds already run in parallel.

    All three handle missing values natively, so no imputation is needed.
    """
    return {
        "lightgbm": LGBMClassifier(subsample_freq=1, random_state=seed, n_jobs=1, verbose=-1),
        "xgboost": XGBClassifier(random_state=seed, n_jobs=1),
        "catboost": CatBoostClassifier(random_seed=seed, thread_count=1, verbose=0, allow_writing_files=False),
    }


def make_candidates(seed: int = SEED) -> dict:
    """Every tunable model. Logistic regression is tuned too, so the comparison is fair."""
    return {"logistic_regression": make_models(seed)["logistic_regression"], **make_boosters(seed)}


SEARCH_SPACES = {
    "logistic_regression": {"logisticregression__C": loguniform(1e-3, 10)},
    "lightgbm": {
        "n_estimators": randint(200, 601),
        "learning_rate": loguniform(0.02, 0.2),
        "num_leaves": randint(7, 48),
        "min_child_samples": randint(5, 60),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.3, 0.7),
        "reg_lambda": loguniform(0.1, 10),
    },
    "xgboost": {
        "n_estimators": randint(200, 601),
        "learning_rate": loguniform(0.02, 0.2),
        "max_depth": randint(3, 8),
        "min_child_weight": randint(1, 10),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.3, 0.7),
        "reg_lambda": loguniform(0.1, 10),
    },
    "catboost": {
        "iterations": randint(200, 601),
        "learning_rate": loguniform(0.03, 0.3),
        "depth": randint(4, 7),
        "l2_leaf_reg": loguniform(1, 10),
        "rsm": uniform(0.3, 0.7),  # share of features tried at each split
    },
}
