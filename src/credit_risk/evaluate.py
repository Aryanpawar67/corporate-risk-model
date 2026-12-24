"""Final evaluation: the only code that scores the test split. Meant to be run once.

Run `python -m credit_risk.evaluate`. It refuses to run again if the results file exists, because
re-scoring after changing the model would turn the test set into a second validation set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from credit_risk.data import SEED, frame_hash, load_splits, xy
from credit_risk.metrics import calibration_error, expected_cost, recall_at_precision, report
from credit_risk.model import RiskModel

RESULTS_FILE = Path("reports/test_results.json")
FIGURE_FILE = Path("reports/test_figures.png")
SIZE_FEATURE = "Attr29"  # logarithm of total assets
METRICS = {  # same definitions as metrics.report
    "pr_auc": average_precision_score,
    "roc_auc": roc_auc_score,
    "recall_at_p50": recall_at_precision,
    "brier": brier_score_loss,
}
N_BOOTSTRAP = 1000


def bootstrap(y, probs: dict[str, np.ndarray], reference: str, n: int = N_BOOTSTRAP) -> dict:
    """95% intervals from resampling test firms. Every model is scored on the same resamples."""
    y = np.asarray(y)
    rng = np.random.default_rng(SEED)
    draws = {name: [] for name in probs}
    while len(draws[reference]) < n:
        rows = rng.integers(0, len(y), len(y))
        if 0 < y[rows].sum() < len(y):
            for name, p in probs.items():
                draws[name].append([metric(y[rows], p[rows]) for metric in METRICS.values()])
    output = {}
    for name, values in draws.items():
        values = np.array(values)
        gap = values[:, 0] - np.array(draws[reference])[:, 0]
        intervals = dict(zip(METRICS, np.percentile(values, [2.5, 97.5], axis=0).T.tolist(), strict=True))
        output[name] = {"intervals": intervals, "pr_auc_gap": np.percentile(gap, [2.5, 97.5]).tolist()}
    return output


def by_company_size(X: pd.DataFrame, y, prob, threshold: float) -> pd.DataFrame:
    """Outcomes per size quartile. The data has no protected attribute, so size stands in for one."""
    frame = pd.DataFrame({"size": X[SIZE_FEATURE], "y": np.asarray(y), "flag": np.asarray(prob) >= threshold})
    frame["size"] = pd.qcut(frame["size"], 4, labels=["smallest", "small", "large", "largest"])
    rows = {}
    for name, g in frame.groupby("size", observed=True):
        rows[name] = {
            "firms": len(g),
            "bankrupt": int(g["y"].sum()),
            "approval_rate": 1 - g["flag"].mean(),
            "good_firms_declined": g.loc[g["y"] == 0, "flag"].mean(),
            "bankruptcies_missed": 1 - g.loc[g["y"] == 1, "flag"].mean(),
        }
    return pd.DataFrame(rows).T


def plot(y, probs: dict[str, np.ndarray], main: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted, "axes.edgecolor": grid})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for (name, p), color in zip(probs.items(), ["#257de0", "#f47230"], strict=False):
        precision, recall, _ = precision_recall_curve(y, p)
        left.plot(recall[:-1], precision[:-1], color=color, linewidth=2, label=name.replace("_", " "))
    left.axhline(np.mean(y), color=muted, linewidth=1, linestyle="--", label="no skill")
    left.set(xlabel="Recall (share of bankruptcies caught)", ylabel="Precision (share of flags that are right)",
             xlim=(0, 1), ylim=(0, 1.02))
    left.set_title("Precision vs recall on the test set", loc="left", color=ink)
    left.legend(frameon=False)

    order = np.argsort(probs[main], kind="stable")
    predicted = [g.mean() for g in np.array_split(probs[main][order], 10)]
    actual = [g.mean() for g in np.array_split(np.asarray(y)[order], 10)]
    top = max(*predicted, *actual) * 1.1
    right.plot([0, top], [0, top], color=muted, linewidth=1, linestyle="--", label="perfectly calibrated")
    right.plot(predicted, actual, "o", color="#257de0", markersize=8, markeredgecolor="white",
               label=f"{main.replace('_', ' ')}, 10 equal-sized groups")
    right.set(xlabel="Predicted bankruptcy rate", ylabel="Actual bankruptcy rate", xlim=(0, top), ylim=(0, top))
    right.set_title("Do the probabilities match reality?", loc="left", color=ink)
    right.legend(frameon=False, loc="upper left")
    for ax in (left, right):
        ax.grid(color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(y, probs: dict[str, np.ndarray], main: str, threshold: float, n_bootstrap: int = N_BOOTSTRAP) -> dict:
    p = probs[main]
    return {
        "models": {name: report(y, q) for name, q in probs.items()},
        "bootstrap": bootstrap(y, probs, reference=main, n=n_bootstrap),
        "decision": {
            "threshold": threshold,
            **{k: report(y, p, threshold)[k] for k in ("accuracy", "precision", "recall")},
            "cost": expected_cost(y, p, threshold),
            "cost_at_0.5": expected_cost(y, p, 0.5),
            "cost_approve_everyone": expected_cost(y, np.zeros(len(y)), 0.5),
        },
        "calibration_error": calibration_error(y, p),
    }


def main() -> None:
    from sklearn.base import clone

    from credit_risk.models import make_candidates, tuned_boosters, tuned_params

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce", action="store_true", help="re-run to check the published numbers")
    args = parser.parse_args()
    if RESULTS_FILE.exists() and not args.reproduce:
        raise SystemExit(f"{RESULTS_FILE} exists: the test set was already used. Use --reproduce only to verify it.")

    splits = load_splits()
    X, y = xy(splits["train"])
    X_test, y_test = xy(splits["test"])
    model = RiskModel.load()
    if model.metadata["data_sha256"] != frame_hash(splits["train"]):
        raise SystemExit("The saved model was trained on different data. Run `python -m credit_risk.train` first.")

    logistic = make_candidates()["logistic_regression"].set_params(**tuned_params()["logistic_regression"])
    boosters = [clone(m).fit(X, y).predict_proba(X_test)[:, 1] for m in tuned_boosters().values()]
    probs = {
        "catboost": model.predict_proba(X_test),
        "logistic_regression": logistic.fit(X, y).predict_proba(X_test)[:, 1],
        "soft_vote": np.mean(boosters, axis=0),
        "majority_class": np.full(len(y_test), y.mean()),
    }
    results = evaluate(y_test, probs, "catboost", model.threshold)
    sizes = by_company_size(X_test, y_test, probs["catboost"], model.threshold)
    results |= {"by_size": sizes.to_dict("index"), "model_version": model.metadata["version"],
                "test_sha256": frame_hash(splits["test"]), "test_rows": len(y_test), "test_bankrupt": int(y_test.sum())}
    if args.reproduce and RESULTS_FILE.exists():
        same = json.loads(RESULTS_FILE.read_text()) == json.loads(json.dumps(results))
        print("Matches the published results exactly." if same else "DIFFERS from the published results.")
    else:
        RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_FILE.write_text(json.dumps(results, indent=2) + "\n")
        plot(y_test, {k: probs[k] for k in ("catboost", "logistic_regression")}, "catboost", FIGURE_FILE)

    print(f"\nTest set: {len(y_test)} firms, {y_test.sum()} bankrupt\n")
    print("| Model | " + " | ".join(METRICS) + " | accuracy | PR-AUC gap to catboost |\n" + "| --- " * 7 + "|")
    for name, scores in results["models"].items():
        ci = results["bootstrap"][name]
        cells = [f"{scores[m]:.3f} [{ci['intervals'][m][0]:.3f}, {ci['intervals'][m][1]:.3f}]" for m in METRICS]
        gap = "-" if name == "catboost" else "[{:+.3f}, {:+.3f}]".format(*ci["pr_auc_gap"])
        print(f"| {name} | " + " | ".join(cells) + f" | {scores['accuracy']:.3f} | {gap} |")
    print("\nDecision at the chosen threshold:", json.dumps(results["decision"], indent=2))
    print(f"Calibration error: {results['calibration_error']:.4f}\n\nBy company size:\n{sizes.round(3).to_string()}")


if __name__ == "__main__":
    main()
