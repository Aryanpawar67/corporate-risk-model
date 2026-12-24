"""Phase 3d: build the model that ships.

Run `python -m credit_risk.train`. CatBoost is fitted on train. Calibration is learned from
out-of-fold train scores. The validation split is used for one thing: choosing the threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import cross_val_predict

from credit_risk.baseline import make_folds
from credit_risk.data import SEED, frame_hash, load_splits, xy
from credit_risk.drift import make_reference
from credit_risk.metrics import best_threshold, calibration_error, expected_cost
from credit_risk.model import RiskModel, calibrate
from credit_risk.models import tuned_boosters
from credit_risk.runs import save_run

COST_MISSED_BANKRUPTCY = 5.0  # relative to wrongly declining one good firm
COST_FALSE_ALARM = 1.0
N_DRIFT_FEATURES = 10


def fit_calibration(method: str, raw: np.ndarray, y) -> dict[str, list[float]]:
    if method == "none":
        return {"platt": [1.0, 0.0]}  # plain sigmoid, which is what CatBoost does itself
    if method == "platt":
        platt = LogisticRegression(C=1e6).fit(raw.reshape(-1, 1), y)
        return {"platt": [float(platt.coef_[0, 0]), float(platt.intercept_[0])]}
    isotonic = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(raw, y)
    return {"x": isotonic.X_thresholds_.tolist(), "y": isotonic.y_thresholds_.tolist()}


def compare_calibration(raw: np.ndarray, y: pd.Series) -> pd.DataFrame:
    """Cross-fitted: each fold is scored by a calibration learned on the other folds."""
    rows = {}
    for method in ("none", "platt", "isotonic"):
        prob = np.zeros(len(y))
        for fit_rows, score_rows in make_folds(SEED + 2).split(raw, y):
            prob[score_rows] = calibrate(raw[score_rows], fit_calibration(method, raw[fit_rows], y.iloc[fit_rows]))
        rows[method] = {"log_loss": log_loss(y, prob), "brier": brier_score_loss(y, prob),
                        "calibration_error": calibration_error(y, prob)}
    return pd.DataFrame(rows).T


def main() -> None:
    splits = load_splits()
    X, y = xy(splits["train"])
    X_val, y_val = xy(splits["val"])
    booster = tuned_boosters()["catboost"]

    oof = cross_val_predict(clone(booster), X, y, cv=make_folds(), method="predict_proba", n_jobs=-1)[:, 1]
    raw = np.log(oof / (1 - oof))  # back to log-odds, the scale RiskModel.raw_score uses
    comparison = compare_calibration(raw, y)
    method = comparison["log_loss"].idxmin()
    print(f"Calibration, cross-fitted on train (chosen: {method})\n{comparison.round(4).to_string()}\n")

    booster.fit(X, y)
    model = RiskModel(booster, fit_calibration(method, raw, y), threshold=0.5)
    val_prob = model.predict_proba(X_val)
    print("Threshold chosen on validation, by the cost of a missed bankruptcy vs a false alarm")
    print("| Cost ratio | Threshold | Theory | Missed | False alarms | Cost | Cost at 0.5 |\n" + "| --- " * 7 + "|")
    for cost_fn in (COST_MISSED_BANKRUPTCY, 10.0, 20.0):
        t = best_threshold(y_val, val_prob, cost_fn, COST_FALSE_ALARM)
        flagged = val_prob >= t
        print(
            f"| {cost_fn:.0f}:1 | {t:.3f} | {1 / (1 + cost_fn):.3f} | {(~flagged & (y_val == 1)).sum()} of {y_val.sum()} "
            f"| {(flagged & (y_val == 0)).sum()} | {expected_cost(y_val, val_prob, t, cost_fn):.0f} "
            f"| {expected_cost(y_val, val_prob, 0.5, cost_fn):.0f} |"
        )
    model.threshold = best_threshold(y_val, val_prob, COST_MISSED_BANKRUPTCY, COST_FALSE_ALARM)

    importance = pd.Series(booster.get_feature_importance(), index=X.columns).sort_values(ascending=False)
    monitored = X[importance.index[:N_DRIFT_FEATURES]]
    references = {name: make_reference(monitored[name]) for name in monitored}
    # Out-of-fold scores: scores on rows the model was fitted on would look too extreme.
    references["score"] = make_reference(calibrate(raw, model.calibration))
    data_hash = frame_hash(splits["train"])
    model.metadata = {
        "version": f"catboost-{data_hash[:8]}",
        "data_sha256": data_hash,
        "calibration_method": method,
        "cost_ratio": COST_MISSED_BANKRUPTCY / COST_FALSE_ALARM,
        "drift_reference": references,
    }
    model.save()
    save_run("train", {"model": "catboost", "calibration": method, "seed": SEED}, data_hash,
             {"threshold": model.threshold, "calibration": comparison.to_dict()})
    print(f"\nSaved {model.metadata['version']} with threshold {model.threshold:.3f}")
    print("Most important ratios:\n" + importance.head(5).round(1).to_string())


if __name__ == "__main__":
    main()
