"""Drift monitoring with the Population Stability Index (PSI).

Run `python -m credit_risk.drift` to score the dataset's other four files as if they were new
batches and compare each with the training data.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

ALERT = 0.2  # common rule of thumb: below 0.1 stable, 0.1 to 0.2 watch, above 0.2 investigate


def make_reference(values, n_bins: int = 10) -> dict[str, list[float]]:
    """Bin edges (deciles) and the share of training rows in each bin. The last bin is 'missing'."""
    values = np.asarray(values, dtype=float)
    inner = np.unique(np.nanquantile(values, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return {"edges": inner.tolist(), "shares": bin_shares(values, inner).tolist()}


def bin_shares(values, edges) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    missing = np.isnan(values)
    counts = np.bincount(np.searchsorted(edges, values[~missing], side="right"), minlength=len(edges) + 1)
    return np.append(counts, missing.sum()) / len(values)


def psi(reference: dict[str, list[float]], values) -> float:
    expected = np.clip(reference["shares"], 1e-4, None)  # avoid log(0) for empty bins
    actual = np.clip(bin_shares(values, reference["edges"]), 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_report(references: dict[str, dict], batch: pd.DataFrame) -> pd.Series:
    """PSI for every monitored column, highest first."""
    return pd.Series({name: psi(ref, batch[name]) for name, ref in references.items()}).sort_values(ascending=False)


def main() -> None:
    from credit_risk.data import clean, download, load_splits, read_arff, xy
    from credit_risk.model import FEATURES, RiskModel
    from credit_risk.runs import save_run

    model = RiskModel.load()
    references = model.metadata["drift_reference"]
    batches = {"validation split (control)": load_splits()["val"]}
    for year in (1, 2, 4, 5):
        batches[f"{year}year.arff"] = clean(read_arff(download(), f"{year}year.arff"))
    print(f"Alert when PSI > {ALERT}\n\n| Batch | Rows | Score PSI | Inputs over alert | Most drifted input |")
    print("| --- " * 5 + "|")
    results = {}
    for name, frame in batches.items():
        X, _ = xy(frame)
        report = drift_report(references, X.assign(score=model.predict_proba(X)))
        inputs = report.drop("score")
        top = inputs.index[0]
        print(
            f"| {name} | {len(X)} | {report['score']:.3f} | {(inputs > ALERT).sum()} of {len(inputs)} "
            f"| {FEATURES[top]} ({inputs.iloc[0]:.3f}) |"
        )
        results[name] = json.loads(report.to_json())
    save_run("drift", {"alert": ALERT}, model.metadata["data_sha256"], results)


if __name__ == "__main__":
    main()
