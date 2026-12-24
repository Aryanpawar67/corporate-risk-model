"""Leakage audit: does a blank value say more about the outcome than it should?

Run `python -m credit_risk.leakage`. Uses the training split, with the removed column put back.
"""

from __future__ import annotations

import pandas as pd

from credit_risk.baseline import cross_validate_model
from credit_risk.data import SEED, clean, download, frame_hash, read_arff, split, xy
from credit_risk.models import make_boosters
from credit_risk.runs import save_run

MIN_MISSING = 20


def missingness_audit(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Bankruptcy rate when each ratio is blank vs filled in, most suspicious first."""
    rows = {}
    for name in X:
        blank = X[name].isna()
        if blank.sum() >= MIN_MISSING:
            rows[name] = {"blank": blank.sum(), "rate_if_blank": y[blank].mean(), "rate_if_present": y[~blank].mean()}
    audit = pd.DataFrame(rows).T
    audit["ratio"] = audit["rate_if_blank"] / audit["rate_if_present"]
    return audit.sort_values("ratio", ascending=False)


def main() -> None:
    train = split(clean(read_arff(download()), drop_leaky=False))["train"]
    X, y = xy(train)
    audit = missingness_audit(X, y)
    print(f"Bankruptcy rate by whether a ratio is blank\n{audit.head(6).round(3).to_string()}\n")

    # Attr11 - Attr18 = (extraordinary items + financial expenses) / total assets
    no_expenses = (X["Attr11"] - X["Attr18"]).abs() < 1e-6
    blank = X["Attr27"].isna()
    print("Firms with zero financial expenses, by how Attr27 was recorded:")
    for label, rows in [("blank", no_expenses & blank), ("filled in", no_expenses & ~blank)]:
        print(f"  {label:10s} {rows.sum():5d} firms, {y[rows].mean():.1%} bankrupt")

    print("\nCatBoost (default settings) PR-AUC, 5-fold CV:")
    variants = {
        "all columns": X,
        "Attr27 replaced by a blank/not-blank flag": X.assign(Attr27=blank.astype(float)),
        "without Attr27": X.drop(columns="Attr27"),
        "without Attr27 and Attr21": X.drop(columns=["Attr27", "Attr21"]),
    }
    model = make_boosters()["catboost"].set_params(iterations=400)
    scores = {}
    for name, features in variants.items():
        folds = cross_validate_model(model, features, y)["pr_auc"]
        scores[name] = {"mean": folds.mean(), "std": folds.std()}
        print(f"  {name:42s} {folds.mean():.3f} ± {folds.std():.3f}")
    save_run("leakage", {"seed": SEED}, frame_hash(train), scores)


if __name__ == "__main__":
    main()
