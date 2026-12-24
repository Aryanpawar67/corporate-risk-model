"""How much of a credit model's score comes from which fields are blank, and can that be trusted?

Run `python -m credit_risk.missing_audit`. The thresholds below were fixed before any non-Polish
dataset was opened. A verdict never says "leak", because these checks cannot prove one.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from scipy.stats import fisher_exact
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from credit_risk.baseline import N_FOLDS, cross_validate_model, make_folds
from credit_risk.data import RAW_ZIP, SEED, clean, download, read_arff, split, xy
from credit_risk.metrics import paired_interval
from credit_risk.models import make_boosters
from credit_risk.runs import save_run

MIN_BLANKS = 20  # ignore columns with fewer blanks (or fewer filled values) than this
MIN_AUC = 0.55  # blanks alone must rank defaults at least this well to count as a signal
N_SHUFFLES = 30
MIN_EXPLAINED = 0.95  # share of blanks a known formula must account for
MIN_CONFLICT_SHARE = 0.01  # share of rows where related columns disagree
MIN_RATE_RATIO = 2.0  # how far the default rate must differ in those rows, in either direction


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: pd.Series
    explained: dict[str, pd.Series] = field(default_factory=dict)  # column -> rows where a blank is expected
    conflict: pd.Series | None = None  # rows where related columns disagree


def blank_pattern(X: pd.DataFrame) -> pd.DataFrame:
    blanks = X.isna()
    count = blanks.sum()
    return blanks.loc[:, (count >= MIN_BLANKS) & (count <= len(X) - MIN_BLANKS)].astype(float)


def blanks_only_auc(blanks: pd.DataFrame, y) -> float:
    """Cross-validated AUC of a model that sees which fields are blank and nothing else."""
    y = np.asarray(y)
    model = LogisticRegression(max_iter=1000)
    return roc_auc_score(y, cross_val_predict(model, blanks, y, cv=make_folds(), method="predict_proba")[:, 1])


def joint_signal(blanks: pd.DataFrame, y, n_jobs: int = -1) -> tuple[float, float]:
    """AUC from blanks alone, and the best AUC seen when the labels are shuffled."""
    rng = np.random.default_rng(SEED)
    labels = [np.asarray(y)] + [rng.permutation(y) for _ in range(N_SHUFFLES)]
    aucs = Parallel(n_jobs=n_jobs)(delayed(blanks_only_auc)(blanks, label) for label in labels)
    return aucs[0], max(aucs[1:])


def hide_blanks(X: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Fill blanks with random real values from the same column.

    A constant such as the median would not hide anything: a tree can split on that exact value.
    """
    rng = np.random.default_rng(seed)
    hidden = X.copy()
    for name in X.columns[X.isna().any()]:
        blank = X[name].isna()
        if not blank.all():
            hidden.loc[blank, name] = rng.choice(X.loc[~blank, name].to_numpy(), blank.sum())
    return hidden


def reliance(X: pd.DataFrame, y: pd.Series, n_jobs: int = -1) -> dict[str, float]:
    """PR-AUC of a boosted model with blanks visible, hidden, and the change with its interval."""
    model = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, random_state=SEED, n_jobs=1, verbose=-1)
    visible = cross_validate_model(model, X, y, n_jobs)["pr_auc"]
    hidden = cross_validate_model(model, hide_blanks(X), y, n_jobs)["pr_auc"]
    return {"visible": visible.mean(), "hidden": hidden.mean(), **paired_interval(hidden, visible, 1 / N_FOLDS)}


def conflict_test(conflict: pd.Series, y: pd.Series) -> dict[str, float]:
    """Do rows whose columns contradict each other have a different default rate?"""
    a, b = y[conflict], y[~conflict]
    p = fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]]).pvalue
    smoothed = ((a.sum() + 0.5) / (len(a) + 1)) / ((b.sum() + 0.5) / (len(b) + 1))
    return {"share": conflict.mean(), "rate": a.mean(), "other_rate": b.mean(), "ratio": smoothed, "p": p}


def audit(data: Dataset, n_jobs: int = -1) -> dict:
    blanks = blank_pattern(data.X)
    result = {"rows": len(data.y), "default_rate": data.y.mean(), "blank_columns": blanks.shape[1], "auc": 0.5,
              "shuffled_auc": 0.5, "best_column": None, "best_column_auc": 0.5}
    if blanks.shape[1]:
        result["auc"], result["shuffled_auc"] = joint_signal(blanks, data.y, n_jobs)
        single = pd.Series({c: roc_auc_score(data.y, blanks[c]) for c in blanks})
        best = (single - 0.5).abs().idxmax()
        result |= {"best_column": best, "best_column_auc": 0.5 + abs(single[best] - 0.5)}
        result["reliance"] = reliance(data.X, data.y, n_jobs)
        if best in data.explained:
            result["explained"] = data.explained[best][blanks[best] == 1].mean()
    if data.conflict is not None:
        result["conflict"] = conflict_test(data.conflict, data.y)
    return result | {"verdict": verdict(result)}


def verdict(result: dict) -> str:
    c = result.get("conflict")
    if c and c["share"] >= MIN_CONFLICT_SHARE and c["p"] < 0.01 and not 1 / MIN_RATE_RATIO < c["ratio"] < MIN_RATE_RATIO:
        return "contradictory data"
    if result["auc"] < MIN_AUC or result["auc"] <= result["shuffled_auc"]:
        return "no signal"
    return "signal, explained" if result.get("explained", 0) >= MIN_EXPLAINED else "signal, unexplained"


# Datasets. The last three state no licence, so they are downloaded for analysis and never redistributed.
RAW = RAW_ZIP.parent
GASTON = (
    RAW / "gaston.csv",
    "https://raw.githubusercontent.com/gastonstat/CreditScoring/master/CreditScoring.csv",
    "b42d4fb62b3c1e3428b295d1f152e71ec79e003f86cfa23d7ddb1fc7ea1f624f",
)
PAKDD = (
    RAW / "pakdd.zip",
    ("https://raw.githubusercontent.com/JLZml/Credit-Scoring-Data-Sets/master/"
     "2.%20PAKDD%202009%20Data%20Mining%20Competition/PAKDD%202010.zip"),
    "9b587294504cbd907ec6d066aab68e65e233eca1be807df127a47da9be6dd69c",
)
LENDING_CLUB = (
    RAW / "lending_club.csv",
    ("https://huggingface.co/datasets/RPD123-byte/credit-risk-datasets/resolve/"
     "6819eb405815005e74f42726ae6776f9d9199120/lending_club_clean.csv"),
    "924ef9f4a305e693994b79703a0218e22a53b1ded8807ebf2b8e85d9b23fe286",
)


def load_polish(year: int) -> Dataset:
    frame = clean(read_arff(download(), f"{year}year.arff"), drop_leaky=False)
    if year == 3:
        frame = split(frame)["train"]  # the main model's validation and test rows stay untouched
    X, y = xy(frame)
    # Attr27 divides by financial expenses, which Attr11 - Attr18 also gives (as a share of assets).
    no_expenses = (X["Attr11"] - X["Attr18"]).abs() < 1e-6
    return Dataset(f"Polish {year}year", X, y, {"Attr27": no_expenses}, conflict=no_expenses & X["Attr27"].notna())


def load_gaston() -> Dataset:
    frame = pd.read_csv(download(*GASTON)).query("Status != 0").reset_index(drop=True)
    X = frame.drop(columns="Status").replace(99999999, np.nan)  # the file's code for missing
    return Dataset("GastonSTAT", X, (frame["Status"] == 2).astype(int))


def load_pakdd() -> Dataset:
    outer = zipfile.ZipFile(download(*PAKDD))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("PAKDD-2010 training data.zip")))
    text = inner.read("PAKDD2010_Modeling_Data.txt")
    frame = pd.read_csv(io.BytesIO(text), sep="\t", header=None, encoding="latin-1", dtype=str, keep_default_na=False)
    frame.columns = [f"col{i}" for i in range(1, 55)]  # numbered as in the official variable list
    frame = frame.apply(lambda c: c.str.strip()).replace({"": np.nan, "NULL": np.nan})
    y = frame["col54"].astype(int)
    explained = {"col18": frame["col17"] == "N", "col39": frame["col38"] == "N"}  # area code blank: no phone given
    # Text becomes category codes; blanks stay blank.
    X = frame.drop(columns=["col1", "col54"]).apply(lambda c: pd.Series(pd.factorize(c)[0]).replace(-1, np.nan))
    return Dataset("PAKDD 2010", X, y, explained)


def load_lending_club() -> Dataset:
    frame = pd.read_csv(download(*LENDING_CLUB))
    rate = frame["int_rate"] / 1200
    expected = frame["loan_amnt"] * rate / (1 - (1 + rate) ** -frame["term"])
    conflict = (frame["installment"] / expected - 1).abs() > 0.02  # instalment does not match the loan's own terms
    return Dataset("Lending Club", frame.drop(columns="default"), frame["default"].astype(int), conflict=conflict)


def load_all() -> Iterator[Dataset]:
    for year in range(1, 6):
        yield load_polish(year)
    yield load_gaston()
    yield load_pakdd()
    yield load_lending_club()


def attr27_detail() -> None:
    """The evidence for dropping Attr27 from the main model (docs/INCIDENTS.md, no. 2)."""
    data = load_polish(3)
    X, y, blank = data.X, data.y, data.X["Attr27"].isna()
    from_sums = X["Attr11"] - X["Attr18"]
    from_ratio = X["Attr22"] / X["Attr27"].where(X["Attr27"] != 0)
    both = (from_sums.abs() >= 1e-6) & from_ratio.notna()
    agree = ((from_ratio / from_sums)[both] - 1).abs() < 0.02
    print(f"\nAttr27 in the main model's training split: {blank.sum()} blanks, {y[blank].mean():.1%} bankrupt; "
          f"others {y[~blank].mean():.1%}")
    print(f"The two ways to compute financial expenses agree within 2% for {agree.mean():.1%} of firms with both")
    print(f"{data.conflict.sum()} contradictory rows: sums say zero, Attr27 implies a median of "
          f"{from_ratio[data.conflict].median():.1%} of assets; {y[data.conflict].mean():.1%} bankrupt")
    model = make_boosters()["catboost"].set_params(iterations=400)
    variants = {"all columns": X, "blank/not-blank flag instead of Attr27": X.assign(Attr27=blank.astype(float)),
                "without Attr27": X.drop(columns="Attr27")}
    for name, features in variants.items():
        folds = cross_validate_model(model, features, y)["pr_auc"]
        print(f"  CatBoost PR-AUC, {name}: {folds.mean():.3f} ± {folds.std():.3f}")


def main() -> None:
    print("| Dataset | Rows | Default rate | Blanks-only AUC (best shuffled) | Best single column | PR-AUC with → without "
          "blanks [95% CI of change] | Blanks explained | Contradictory rows: share, default rate vs rest | Verdict |")
    print("| --- " * 9 + "|")
    for data in load_all():
        r = audit(data)
        gain, c = r["reliance"], r.get("conflict")
        cells = [
            data.name,
            f"{r['rows']:,}",
            f"{r['default_rate']:.1%}",
            f"{r['auc']:.3f} ({r['shuffled_auc']:.3f})",
            f"{r['best_column']} {r['best_column_auc']:.3f}",
            f"{gain['visible']:.3f} → {gain['hidden']:.3f} [{gain['low']:+.3f}, {gain['high']:+.3f}]",
            f"{r['explained']:.0%}" if "explained" in r else "no rule",
            f"{c['share']:.1%}, {c['rate']:.1%} vs {c['other_rate']:.1%}" if c else "no rule",
            r["verdict"],
        ]
        print("| " + " | ".join(cells) + " |", flush=True)
        save_run("missing_audit", {"dataset": data.name, "seed": SEED}, "", {k: str(v) for k, v in r.items()})
    attr27_detail()


if __name__ == "__main__":
    main()
