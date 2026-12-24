"""Phase 1 baselines: majority class and logistic regression, scored by CV on the training split.

Run `python -m credit_risk.baseline`. The validation and test splits are not used here.
"""

from __future__ import annotations

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

from credit_risk.data import SEED, frame_hash, load_splits, xy
from credit_risk.metrics import report
from credit_risk.runs import save_run

N_FOLDS = 5
COLUMNS = ["pr_auc", "roc_auc", "recall_at_p50", "brier", "accuracy"]


def make_folds(seed: int = SEED) -> StratifiedKFold:
    """The folds every model in the project is compared on."""
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)


def make_models(seed: int = SEED) -> dict:
    return {
        "majority_class": DummyClassifier(strategy="prior"),
        # The ratios have extreme outliers (up to 1e6), so map each to a normal shape by rank.
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=seed),
            LogisticRegression(C=0.1, max_iter=2000),
        ),
    }


def score(model, X, y) -> dict[str, float]:
    return report(y, model.predict_proba(X)[:, 1])


def cross_validate_model(model, X, y, n_jobs: int = -1) -> pd.DataFrame:
    """One row per fold. Imputation and scaling are refitted inside each training fold."""
    result = cross_validate(model, X, y, cv=make_folds(), scoring=score, n_jobs=n_jobs, error_score="raise")
    return pd.DataFrame({k.removeprefix("test_"): v for k, v in result.items() if k.startswith("test_")})


def main() -> None:
    train = load_splits()["train"]
    X, y = xy(train)
    data_hash = frame_hash(train)
    print(f"{N_FOLDS}-fold CV on train: {len(y)} rows, {y.mean():.2%} bankrupt. Accuracy uses threshold 0.5.\n")
    print("| Model | " + " | ".join(COLUMNS) + " |\n" + "| --- " * (len(COLUMNS) + 1) + "|")
    for name, model in make_models().items():
        folds = cross_validate_model(model, X, y)
        mean, std = folds.mean(), folds.std()
        print(f"| {name} | " + " | ".join(f"{mean[c]:.3f} ± {std[c]:.3f}" for c in COLUMNS) + " |")
        config = {"model": name, "params": repr(model), "seed": SEED, "folds": N_FOLDS}
        save_run("baseline", config, data_hash, {"mean": mean.to_dict(), "std": std.to_dict()})


if __name__ == "__main__":
    main()
