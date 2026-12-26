# Corporate Bankruptcy Risk Model

[![CI](https://github.com/Aryanpawar67/corporate-risk-model/actions/workflows/ci.yml/badge.svg)](https://github.com/Aryanpawar67/corporate-risk-model/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

Predicts whether a company will go bankrupt within 3 years, and returns a calibrated probability, an approve/decline
decision and the reasons behind it. Built end to end: data checks, experiments, model, API, monitoring and CI.

**[Try the live demo](https://corporate-risk-model.vercel.app)** · [API docs](https://corporate-risk-model.vercel.app/docs) · [Detailed results](docs/RESULTS.md) · [Incident log](docs/INCIDENTS.md)

![Demo: a company scored at 33% risk, declined, with its top three reasons](reports/demo.png)

## Results at a glance

| | |
| --- | --- |
| **Ranking quality** | PR-AUC **0.382**, about 8 times better than chance (0.048). Mean of 50 random splits, 10,321 companies |
| **Against a simpler model** | Beats tuned logistic regression (0.330) by 0.052 [0.002, 0.102] |
| **Probabilities you can use** | Calibration error cut from 0.021 to 0.004 |
| **Original held-out test split** | PR-AUC 0.256. An unusually hard split, [investigated here](docs/RESULTS.md#why-the-test-split-scored-so-low) |

Only 4.8% of companies go bankrupt, so a model that approves everyone is 95% accurate and useless. That is why accuracy is
not the headline.

## I found my own model cheating

The first version scored **0.62** on the test set. Then I read a real API response: a company was rated 99% likely to fail
*because one field was blank*.

- That blank alone predicted bankruptcy as well as the ratio it replaced, and the column contradicted two others in a third of rows.
- I removed it and re-ran everything. On the same test set, the score fell to **0.26**.
- I then audited [four public credit sources](docs/MISSING_DATA_AUDIT.md) for the same problem. Only this dataset had it.

The full story, including a wrong explanation I had to correct, is in the [incident log](docs/INCIDENTS.md).

## Popular techniques, tested instead of assumed

| Technique | Did it help? | Evidence |
| --- | --- | --- |
| Three-model ensemble | No | +0.006 PR-AUC, within noise, so one model ships |
| SMOTE oversampling | No | PR-AUC about 17% lower on average across three boosters |
| Class weights | No | About 5% lower on average |
| Probability calibration | **Yes** | Platt scaling beat isotonic and no calibration |
| Parallel training | **Yes** | 18% faster for three boosters, 61% for cross-validation |

Every number has a command that reproduces it. Details: [docs/RESULTS.md](docs/RESULTS.md).

## Architecture

```text
UCI zip ──► data.py ──────────► train 60% ──► tune / imbalance / ensemble   (cross-validation experiments)
 checksum   drop near-copies        │
            drop suspect column      │
            shuffle + stratify      └───────► train.py: CatBoost + Platt calibration
                                                 ▲                 │
                                val 20% ─────────┘ (threshold)     ▼
                                                              artifacts/ ──► api.py  POST /score
                                test 20% ──► evaluate.py (once)    └───────► drift.py  (PSI alerts)
```

## Run it

```bash
docker build -t corporate-risk-model . && docker run -p 8000:8000 corporate-risk-model   # open localhost:8000
```

```bash
uv sync && uv run pytest -q                         # install and test
uv run python -m credit_risk.train                  # download data, train, calibrate, choose the threshold
uv run python -m credit_risk.evaluate --reproduce   # check the published test results
```

<details><summary>All experiment commands</summary>

| Command (`uv run python -m credit_risk.…`) | What it does |
| --- | --- |
| `data` | Download, clean and split |
| `missing_audit` | Do blank fields predict default? |
| `baseline`, `tune` | Baselines, then tuned single models |
| `imbalance`, `ensemble` | SMOTE and class weights; soft vote and stacking |
| `benchmark` | Serial vs parallel training |
| `gap`, `gap --all-firms` | Why the test split scored low |
| `drift` | PSI on inputs and scores against other batches |

</details>

## Limits

- At the shipped threshold it caught 33% of bankruptcies on the test split. It can order an analyst's queue; it cannot approve loans by itself.
- Trained on Polish companies from 2000 to 2013. It needs retraining and validation before use anywhere else.
- No untouched test data remains, so the model is frozen until there is new data.

More: [model card](docs/MODEL_CARD.md) (including errors by company size) · [design decisions](docs/DESIGN.md) ·
Data: [UCI Polish Companies Bankruptcy](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data), CC BY 4.0

Code is under the [MIT licence](LICENSE). The dataset, and the two example companies taken from it, stay under CC BY 4.0.
