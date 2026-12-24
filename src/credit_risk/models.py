"""The gradient-boosting models and the settings searched for each."""

from __future__ import annotations

import json
from pathlib import Path

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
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

PARAMS_FILE = Path("configs/tuned_params.json")


def tuned_params(path: Path = PARAMS_FILE) -> dict[str, dict]:
    """Settings chosen by `credit_risk.tune`."""
    return json.loads(path.read_text())


def tuned_boosters(seed: int = SEED) -> dict:
    params = tuned_params()
    return {name: model.set_params(**params[name]) for name, model in make_boosters(seed).items()}


def make_stack(boosters: dict, inner_folds: int = 3, seed: int = SEED) -> StackingClassifier:
    """Logistic regression on top of the boosters, trained on out-of-fold predictions so it cannot see their overfit."""
    return StackingClassifier(
        estimators=list(boosters.items()),
        final_estimator=LogisticRegression(),
        cv=StratifiedKFold(inner_folds, shuffle=True, random_state=seed),
        stack_method="predict_proba",
        n_jobs=1,
    )
