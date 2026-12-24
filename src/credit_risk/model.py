"""The shipped model: CatBoost, a calibration step, a decision threshold and reason codes.

It is stored as CatBoost's own format plus a readable JSON file, not a pickle, so loading it
cannot run arbitrary code. This module avoids training-only imports to keep the API light.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

ARTIFACT_DIR = Path("artifacts")
FEATURES: dict[str, str] = json.loads(files("credit_risk").joinpath("features.json").read_text())


@dataclass
class RiskModel:
    classifier: CatBoostClassifier
    calibration: dict[str, list[float]]  # maps the raw score (log-odds) to a probability, see `calibrate`
    threshold: float
    metadata: dict = field(default_factory=dict)

    def raw_score(self, X: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict(X[self.classifier.feature_names_], prediction_type="RawFormulaVal")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated P(bankrupt)."""
        return calibrate(self.raw_score(X), self.calibration)

    def reasons(self, X: pd.DataFrame, top: int = 3) -> list[list[dict]]:
        """For each row, the ratios that pushed its risk up the most (SHAP values, in log-odds)."""
        X = X[self.classifier.feature_names_]
        shap = self.classifier.get_feature_importance(Pool(X), type="ShapValues")[:, :-1]  # last column: base value
        output = []
        for row, contributions in zip(X.to_numpy(dtype=float), shap, strict=True):
            order = [i for i in np.argsort(-contributions)[:top] if contributions[i] > 0]
            output.append(
                [
                    {
                        "feature": X.columns[i],
                        "description": FEATURES.get(X.columns[i], X.columns[i]),
                        "value": None if np.isnan(row[i]) else float(row[i]),
                        "contribution": round(float(contributions[i]), 3),
                    }
                    for i in order
                ]
            )
        return output

    def save(self, folder: Path = ARTIFACT_DIR) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.classifier.save_model(str(folder / "model.cbm"))
        details = {"threshold": self.threshold, "calibration": self.calibration, "metadata": self.metadata}
        (folder / "model.json").write_text(json.dumps(details, indent=2) + "\n")

    @classmethod
    def load(cls, folder: Path = ARTIFACT_DIR) -> RiskModel:
        details = json.loads((folder / "model.json").read_text())
        classifier = CatBoostClassifier().load_model(str(folder / "model.cbm"))
        return cls(classifier, details["calibration"], details["threshold"], details["metadata"])


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def calibrate(raw: np.ndarray, calibration: dict[str, list[float]]) -> np.ndarray:
    """Platt scaling is {"platt": [slope, intercept]}; isotonic is a step table {"x": [...], "y": [...]}."""
    if "platt" in calibration:
        slope, intercept = calibration["platt"]
        return sigmoid(slope * raw + intercept)
    return np.interp(raw, calibration["x"], calibration["y"])
