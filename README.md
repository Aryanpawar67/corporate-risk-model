# Corporate Credit Risk Model

> Gradient-boosting ensemble (LightGBM, XGBoost, CatBoost) that flags high-risk borrowers, with honest imbalanced-data metrics, calibrated thresholds and a scoring API.

**Status:** 🚧 in progress · Project 5 of my [AI engineer portfolio](#)
**Real role it mirrors:** Credit-risk / ML engineer at a bank or NBFC.

**Live demo:** _coming soon_ · **1-min video:** _coming soon_

## The problem and who uses it

_TODO_

## Architecture

```text
TODO: diagram
```

## Results (measured, before → after)

5-fold CV on the training split (6,192 companies, 4.8% bankrupt), mean ± std. The test set has not been scored yet.

| Model | PR-AUC | ROC-AUC | Recall at 50% precision | Brier | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Majority class | 0.048 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.046 ± 0.000 | 0.952 ± 0.000 |
| Logistic regression | 0.388 ± 0.072 | 0.873 ± 0.018 | 0.375 ± 0.142 | 0.036 ± 0.003 | 0.953 ± 0.004 |

**Why accuracy is last:** calling every company safe scores 95.2% and catches no bankruptcies.

Reproduce with `uv run python -m credit_risk.baseline`. Metric definitions are in [docs/DESIGN.md](docs/DESIGN.md).

## One failure and what I changed

See [docs/INCIDENTS.md](docs/INCIDENTS.md).

## Roadmap

| Phase | When | Done when | Status |
| --- | --- | --- | --- |
| 1. Data and baseline | TBD | Leak-free split; logistic-regression baseline scored | ✅ |
| 2. Single models | TBD | LightGBM, XGBoost, CatBoost tuned with CV on identical folds | ⬜ |
| 3. Ensemble, SMOTE, thresholds | TBD | Ensemble vs best single model, SMOTE inside folds, threshold chosen on validation | ⬜ |
| 4. Ship | TBD | Scoring API in Docker, model card, final numbers measured | ⬜ |

**Senior-level additions**

- [ ] SMOTE applied only inside training folds (imblearn Pipeline), never before the split
- [ ] Probability calibration and reason codes for each decision
- [ ] Drift monitoring (PSI) on inputs and score distribution

## Run it locally

```bash
uv sync
uv run pytest
uv run python -m credit_risk.data      # download, clean, split
uv run python -m credit_risk.baseline  # baseline table
```

Data: [UCI Polish Companies Bankruptcy](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data), CC BY 4.0.

Design decisions: [docs/DESIGN.md](docs/DESIGN.md)
