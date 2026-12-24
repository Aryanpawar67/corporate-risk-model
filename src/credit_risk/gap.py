"""Why is the test PR-AUC (0.256) so far below the cross-validated one (0.384)?

Run `python -m credit_risk.gap` (about 5 minutes on 10 cores). The test split is not scored here: its published score is only read.

1. Nested CV: settings are re-tuned inside each outer training fold, so the outer score has no tuning optimism.
2. Split luck: how much does PR-AUC move when train and validation firms are re-split at random and the
   model is retrained each time?
3. The validation split, which was used only to choose the threshold, gives a second independent score.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold, StratifiedShuffleSplit

from credit_risk.baseline import cross_validate_model, make_folds
from credit_risk.data import SEED, frame_hash, load_splits, xy
from credit_risk.evaluate import RESULTS_FILE
from credit_risk.model import RiskModel
from credit_risk.models import SEARCH_SPACES, make_boosters, tuned_boosters
from credit_risk.runs import save_run
from credit_risk.tune import N_CANDIDATES

N_RESPLITS = 100


def fit_score(model, X, y, fit_rows, score_rows) -> float:
    model = clone(model).fit(X.iloc[fit_rows], y.iloc[fit_rows])
    return average_precision_score(y.iloc[score_rows], model.predict_proba(X.iloc[score_rows])[:, 1])


def nested_cv(model, space, X, y, n_candidates: int = N_CANDIDATES, inner_folds: int = 3, n_jobs: int = -1) -> list[float]:
    """Outer-fold PR-AUC when the settings are chosen without ever seeing that fold."""
    candidates = [clone(model).set_params(**p) for p in ParameterSampler(space, n_candidates, random_state=SEED)]
    outer = list(make_folds().split(X, y))
    inner = StratifiedKFold(inner_folds, shuffle=True, random_state=SEED)
    jobs = [
        (c, train[a], train[b])
        for train, _ in outer
        for c in candidates
        for a, b in inner.split(X.iloc[train], y.iloc[train])
    ]
    run = Parallel(n_jobs=n_jobs)
    scores = np.reshape(run(delayed(fit_score)(c, X, y, a, b) for c, a, b in jobs), (len(outer), n_candidates, -1))
    winners = scores.mean(axis=2).argmax(axis=1)
    return run(delayed(fit_score)(candidates[w], X, y, tr, te) for w, (tr, te) in zip(winners, outer, strict=True))


def resplit_scores(model, X, y, n_splits: int = N_RESPLITS, n_jobs: int = -1) -> np.ndarray:
    """Retrain and score on many random 75/25 splits: the same sizes as the real train and test splits."""
    splitter = StratifiedShuffleSplit(n_splits, test_size=0.25, random_state=SEED)
    return np.array(Parallel(n_jobs=n_jobs)(delayed(fit_score)(model, X, y, a, b) for a, b in splitter.split(X, y)))


def main() -> None:
    splits = load_splits()
    X, y = xy(splits["train"])
    X_val, y_val = xy(splits["val"])
    test_score = json.loads(RESULTS_FILE.read_text())["models"]["catboost"]["pr_auc"]

    booster = tuned_boosters()["catboost"]
    plain = cross_validate_model(booster, X, y)["pr_auc"].tolist()
    nested = nested_cv(make_boosters()["catboost"], SEARCH_SPACES["catboost"], X, y)
    pooled_X, pooled_y = pd.concat([X, X_val], ignore_index=True), pd.concat([y, y_val], ignore_index=True)
    resplits = resplit_scores(booster, pooled_X, pooled_y)
    low, high = np.percentile(resplits, [2.5, 97.5])
    val_score = average_precision_score(y_val, RiskModel.load().predict_proba(X_val))

    print(f"Plain CV, tuned settings          {np.mean(plain):.3f} ± {np.std(plain, ddof=1):.3f}")
    print(f"Nested CV, no tuning optimism     {np.mean(nested):.3f} ± {np.std(nested, ddof=1):.3f}")
    print(f"Validation split                  {val_score:.3f}")
    print(f"Test split (published)            {test_score:.3f}")
    print(f"\n{N_RESPLITS} random re-splits: mean {resplits.mean():.3f}, 95% range [{low:.3f}, {high:.3f}], "
          f"lowest {resplits.min():.3f}; {(resplits <= test_score).sum()} as low as the test split")
    save_run("gap", {"model": "catboost", "seed": SEED}, frame_hash(splits["train"]),
             {"plain": plain, "nested": nested, "val": val_score, "resplits": resplits.tolist()})


if __name__ == "__main__":
    main()
