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

| Metric | Baseline | Current |
| --- | --- | --- |
| _TODO_ | | |

## One failure and what I changed

See [docs/INCIDENTS.md](docs/INCIDENTS.md).

## Roadmap

| Phase | When | Done when | Status |
| --- | --- | --- | --- |
| 1. Data and baseline | TBD | Leak-free split; logistic-regression baseline scored | ⬜ |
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
```

Design decisions: [docs/DESIGN.md](docs/DESIGN.md)
