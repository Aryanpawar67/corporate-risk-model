"""Phase 2: tune each single model, then compare them on identical folds of the training split.

Run `python -m credit_risk.tune`. Settings are chosen on one shuffle of the folds and scored on
another, so a model is not graded on the exact folds that picked its settings.
The validation and test splits are not used here.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV

from credit_risk.baseline import COLUMNS, N_FOLDS, cross_validate_model, make_folds
from credit_risk.data import SEED, frame_hash, load_splits, xy
from credit_risk.models import SEARCH_SPACES, make_candidates
from credit_risk.runs import save_run

TUNE_SEED = SEED + 1  # fold shuffle used only for choosing settings
N_CANDIDATES = 15
PARAMS_FILE = Path("configs/tuned_params.json")


def tune(name: str, model, X, y, n_candidates: int = N_CANDIDATES, n_jobs: int = -1) -> dict:
    """Best settings by mean PR-AUC over a random search."""
    search = RandomizedSearchCV(
        model,
        SEARCH_SPACES[name],
        n_iter=n_candidates,
        scoring="average_precision",
        cv=make_folds(TUNE_SEED),
        random_state=SEED,
        n_jobs=n_jobs,
        refit=False,
        error_score="raise",
    )
    return search.fit(X, y).best_params_


def paired_gain(folds: pd.DataFrame, reference: pd.DataFrame, metric: str = "pr_auc") -> dict:
    """Fold-by-fold difference. Both models saw the same folds, so fold difficulty cancels out."""
    gain = folds[metric] - reference[metric]
    return {"mean": float(gain.mean()), "std": float(gain.std()), "folds_won": int((gain > 0).sum())}


def main() -> None:
    train = load_splits()["train"]
    X, y = xy(train)
    data_hash = frame_hash(train)
    params, results = {}, {}
    for name, model in make_candidates().items():
        params[name] = tune(name, model, X, y)
        results[name] = cross_validate_model(clone(model).set_params(**params[name]), X, y)
        print(f"tuned {name}: {params[name]}", flush=True)

    PARAMS_FILE.parent.mkdir(parents=True, exist_ok=True)
    PARAMS_FILE.write_text(json.dumps(params, indent=2) + "\n")

    best = max(results, key=lambda name: results[name]["pr_auc"].mean())
    print(f"\nBest by mean PR-AUC: {best}\n")
    print("| Model | " + " | ".join(COLUMNS) + f" | PR-AUC gap to {best} | folds won |")
    print("| --- " * (len(COLUMNS) + 3) + "|")
    for name, folds in results.items():
        mean, std = folds.mean(), folds.std()
        gap = paired_gain(folds, results[best])
        cells = [f"{mean[c]:.3f} ± {std[c]:.3f}" for c in COLUMNS]
        cells += ["-", "-"] if name == best else [f"{gap['mean']:+.3f} ± {gap['std']:.3f}", f"{gap['folds_won']}/{N_FOLDS}"]
        print(f"| {name} | " + " | ".join(cells) + " |")
        config = {"model": name, "params": params[name], "seed": SEED, "tune_seed": TUNE_SEED, "n_candidates": N_CANDIDATES}
        save_run("tune", config, data_hash, {"mean": mean.to_dict(), "std": std.to_dict(), "gap_to_best": gap})


if __name__ == "__main__":
    main()
