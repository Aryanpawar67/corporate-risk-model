"""Phase 3a: does SMOTE help? Compare it with class weights and with doing nothing.

Run `python -m credit_risk.imbalance`. All resampling happens inside each training fold.

SMOTE cannot run on missing values, so it also forces imputation. The `imputed` arm does the
imputation without SMOTE, which separates the effect of SMOTE from the effect of imputing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer

from credit_risk.baseline import COLUMNS, N_FOLDS, cross_validate_model
from credit_risk.compare import format_interval, paired_interval
from credit_risk.data import SEED, frame_hash, load_splits, xy
from credit_risk.models import tuned_boosters
from credit_risk.runs import save_run


def make_arms(model, y, seed: int = SEED) -> dict:
    def prepared(*extra_steps):
        # SMOTE interpolates between nearest neighbours, so outliers of 1e6 would dominate the
        # distances. Ranking each ratio first fixes that and does not affect tree splits.
        return make_pipeline(
            QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=seed),
            SimpleImputer(strategy="median"),
            *extra_steps,
            clone(model),
        ).set_output(transform="default")

    return {
        "neither": clone(model),
        "class_weight": clone(model).set_params(scale_pos_weight=float((y == 0).sum() / (y == 1).sum())),
        "imputed": prepared(),
        "smote": prepared(SMOTE(random_state=seed)),
    }


def main() -> None:
    train = load_splits()["train"]
    X, y = xy(train)
    data_hash = frame_hash(train)
    print("| Model | Arm | " + " | ".join(COLUMNS) + " | PR-AUC vs neither [95% CI] | Verdict |")
    print("| --- " * (len(COLUMNS) + 4) + "|")
    pooled: dict[str, list[np.ndarray]] = {}
    for name, model in tuned_boosters().items():
        results: dict[str, pd.DataFrame] = {}
        for arm, pipeline in make_arms(model, y).items():
            folds = results[arm] = cross_validate_model(pipeline, X, y)
            pooled.setdefault(arm, []).append(folds["pr_auc"].to_numpy())
            mean, std = folds.mean(), folds.std()
            gain = paired_interval(folds["pr_auc"], results["neither"]["pr_auc"], 1 / N_FOLDS)
            cells = " | ".join(f"{mean[c]:.3f} ± {std[c]:.3f}" for c in COLUMNS)
            print(f"| {name} | {arm} | {cells} | {'- | -' if arm == 'neither' else format_interval(gain)} |", flush=True)
            config = {"model": name, "arm": arm, "seed": SEED, "folds": N_FOLDS}
            save_run("imbalance", config, data_hash, {"mean": mean.to_dict(), "std": std.to_dict(), "gain": gain})
    print("\nMean PR-AUC over the three boosters, relative to neither:")
    base = np.mean(pooled["neither"])
    for arm, values in pooled.items():
        print(f"  {arm:12s} {np.mean(values):.3f}  ({np.mean(values) / base - 1:+.1%})")


if __name__ == "__main__":
    main()
