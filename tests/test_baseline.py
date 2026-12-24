import json

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from credit_risk.baseline import N_FOLDS, cross_validate_model, make_models
from credit_risk.metrics import recall_at_precision
from credit_risk.runs import save_run


def test_logistic_regression_beats_majority_class_with_missing_data():
    X, y = make_classification(n_samples=800, n_features=8, weights=[0.9], class_sep=2, random_state=0)
    X[::7, 0] = np.nan
    results = {n: cross_validate_model(m, pd.DataFrame(X), pd.Series(y), n_jobs=1) for n, m in make_models().items()}
    assert len(results["logistic_regression"]) == N_FOLDS
    assert results["majority_class"]["roc_auc"].mean() == pytest.approx(0.5)
    assert results["logistic_regression"]["pr_auc"].mean() > 2 * results["majority_class"]["pr_auc"].mean()


def test_recall_at_precision():
    y = [0, 0, 1, 1]
    assert recall_at_precision(y, [0.1, 0.8, 0.7, 0.9], 0.9) == 0.5  # only the top score is clean
    assert recall_at_precision(y, [0.9, 0.8, 0.2, 0.1], 0.9) == 0.0


def test_save_run_records_data_hash(tmp_path):
    path = save_run("baseline", {"seed": 1}, "abc", {"pr_auc": 0.5}, tmp_path)
    assert json.loads(path.read_text())["data_sha256"] == "abc"
