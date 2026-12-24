"""Phase 3b: do soft voting or stacking beat the best single model?

Run `python -m credit_risk.ensemble`. Uses 5-fold CV repeated 3 times on the training split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold

from credit_risk.baseline import COLUMNS, N_FOLDS
from credit_risk.compare import format_interval, paired_interval
from credit_risk.data import SEED, frame_hash, load_splits, xy
from credit_risk.metrics import report
from credit_risk.models import make_stack, tuned_boosters
from credit_risk.runs import save_run

N_REPEATS = 3


def score_fold(boosters: dict, X, y, train_rows, test_rows) -> dict[str, dict[str, float]]:
    """Fit the stack once; its fitted base models also give the single-model and soft-vote scores."""
    stack = make_stack(boosters).fit(X.iloc[train_rows], y.iloc[train_rows])
    X_test, y_test = X.iloc[test_rows], y.iloc[test_rows]
    probs = {name: m.predict_proba(X_test)[:, 1] for name, m in stack.named_estimators_.items() if m != "drop"}
    singles = list(probs.values())
    probs["soft_vote"] = np.mean(singles, axis=0)
    probs["stacking"] = stack.predict_proba(X_test)[:, 1]
    return {name: report(y_test, p) for name, p in probs.items()}


def compare(boosters: dict, X, y, n_repeats: int = N_REPEATS, n_jobs: int = -1) -> dict[str, pd.DataFrame]:
    cv = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=n_repeats, random_state=SEED)
    folds = Parallel(n_jobs=n_jobs)(delayed(score_fold)(boosters, X, y, tr, te) for tr, te in cv.split(X, y))
    return {name: pd.DataFrame([fold[name] for fold in folds]) for name in folds[0]}


def main() -> None:
    train = load_splits()["train"]
    X, y = xy(train)
    boosters = tuned_boosters()
    results = compare(boosters, X, y)
    best_single = max(boosters, key=lambda name: results[name]["pr_auc"].mean())
    print(f"{N_FOLDS}-fold CV x {N_REPEATS} repeats on train. Best single model: {best_single}\n")
    print("| Model | " + " | ".join(COLUMNS) + f" | PR-AUC vs {best_single} [95% CI] | Verdict |")
    print("| --- " * (len(COLUMNS) + 3) + "|")
    for name, folds in results.items():
        mean, std = folds.mean(), folds.std()
        gain = paired_interval(folds["pr_auc"], results[best_single]["pr_auc"], 1 / N_FOLDS)
        cells = " | ".join(f"{mean[c]:.3f} ± {std[c]:.3f}" for c in COLUMNS)
        print(f"| {name} | {cells} | {'- | -' if name == best_single else format_interval(gain)} |")
        config = {"model": name, "seed": SEED, "folds": N_FOLDS, "repeats": N_REPEATS}
        save_run("ensemble", config, frame_hash(train), {"mean": mean.to_dict(), "std": std.to_dict(), "gain": gain})


if __name__ == "__main__":
    main()
