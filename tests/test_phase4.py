import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier
from fastapi.testclient import TestClient

from credit_risk.api import app
from credit_risk.drift import ALERT, make_reference, psi
from credit_risk.evaluate import by_company_size, evaluate, plot
from credit_risk.metrics import calibration_error, expected_cost
from credit_risk.model import FEATURES, RiskModel, sigmoid
from credit_risk.train import compare_calibration, fit_calibration

EXAMPLES = Path(__file__).parent.parent / "examples"
client = TestClient(app)


def example(name):
    return json.loads((EXAMPLES / f"{name}_company.json").read_text())


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 3)), columns=["Attr1", "Attr2", "Attr29"])
    y = pd.Series((X["Attr1"] + rng.normal(scale=0.3, size=400) > 1).astype(int))
    X.iloc[::10, 1] = np.nan
    booster = CatBoostClassifier(iterations=30, verbose=0, thread_count=1, allow_writing_files=False).fit(X, y)
    return RiskModel(booster, {"platt": [1.0, 0.0]}, 0.3, {"version": "toy"}), X, y


def test_model_survives_save_and_load(toy, tmp_path):
    model, X, _ = toy
    model.save(tmp_path)
    loaded = RiskModel.load(tmp_path)
    np.testing.assert_allclose(loaded.predict_proba(X), model.predict_proba(X))
    assert loaded.threshold == 0.3


def test_reasons_name_the_ratio_that_drives_the_risk(toy):
    model, X, _ = toy
    riskiest = X.iloc[[int(np.argmax(model.predict_proba(X)))]]
    reasons = model.reasons(riskiest)[0]
    assert reasons[0]["feature"] == "Attr1"
    assert reasons[0]["description"] == FEATURES["Attr1"]
    assert all(r["contribution"] > 0 for r in reasons)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibration_fixes_overconfident_scores(method):
    rng = np.random.default_rng(0)
    truth = rng.normal(-2, 1, 4000)
    y = pd.Series((rng.random(4000) < sigmoid(truth)).astype(int))
    errors = compare_calibration(3 * truth, y)["calibration_error"]  # scores three times too extreme
    assert errors[method] < errors["none"] / 2
    assert fit_calibration("none", truth, y) == {"platt": [1.0, 0.0]}


def test_psi_is_near_zero_without_drift_and_alerts_on_a_shift():
    rng = np.random.default_rng(0)
    reference = make_reference(rng.normal(size=5000))
    assert psi(reference, rng.normal(size=5000)) < 0.02
    assert psi(reference, rng.normal(1, 1, 5000)) > ALERT
    assert psi(reference, np.where(rng.random(5000) < 0.3, np.nan, rng.normal(size=5000))) > ALERT  # new missingness


def test_cost_and_calibration_error():
    assert expected_cost([1, 1, 0, 0], [0.9, 0.1, 0.8, 0.2], 0.5, cost_fn=5) == 6  # one miss, one false alarm
    assert calibration_error(np.array([0, 1] * 50), np.full(100, 0.5)) == pytest.approx(0)


def test_final_evaluation_on_synthetic_data(toy, tmp_path):
    model, X, y = toy
    probs = {"catboost": model.predict_proba(X), "majority_class": np.full(len(y), y.mean())}
    results = evaluate(y, probs, "catboost", 0.3, n_bootstrap=100)
    json.dumps(results)
    low, high = results["bootstrap"]["catboost"]["intervals"]["pr_auc"]
    assert low <= results["models"]["catboost"]["pr_auc"] <= high
    assert results["bootstrap"]["majority_class"]["pr_auc_gap"][1] < 0
    sizes = by_company_size(X, y, probs["catboost"], 0.3)
    assert sizes["firms"].sum() == len(y)
    plot(y, probs, "catboost", tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 0


def test_api_scores_the_example_companies():
    risky = client.post("/score", json=example("risky")).json()
    healthy = client.post("/score", json=example("healthy")).json()
    assert risky["decision"] == "decline" and healthy["decision"] == "approve"
    assert risky["probability"] >= risky["threshold"] > healthy["probability"]
    assert 1 <= len(risky["reasons"]) <= 3
    assert client.get("/health").json()["status"] == "ok"


def test_api_rejects_bad_input():
    good = example("healthy")
    assert client.post("/score", json=good | {"Attr99": 1.0}).status_code == 422
    assert client.post("/score", json=good | {"Attr1": "abc"}).status_code == 422
    assert client.post("/score", json={"Attr1": 0.1}).status_code == 422


def test_api_does_not_log_financials(caplog):
    caplog.set_level("INFO", logger="uvicorn.error")
    client.post("/score", json=example("healthy"))
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "probability=" in logged
    assert str(example("healthy")["Attr1"]) not in logged


def test_demo_page_and_examples():
    assert "Will this company go bankrupt" in client.get("/").text
    assert client.get("/examples/risky").json() == example("risky")
    assert client.get("/examples/other").status_code == 422
