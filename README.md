# Corporate Credit Risk Model

> Predicts which companies will go bankrupt within 3 years, and gives a calibrated probability, an approve/decline decision and the reasons behind it.

**Real role it mirrors:** Credit-risk / ML engineer at a bank or NBFC. Project 5 of my AI engineer portfolio.

## The problem and who uses it

A credit analyst has a company's financial ratios and must decide whether to lend. Bankruptcies are rare (4.8% here), so a
model that approves everyone is 95% accurate and useless. This project is built around that trap: it measures what matters
to a lender, and it tests popular fixes such as SMOTE and ensembling instead of assuming they work.

## The most important thing I found

My first version scored **0.62 PR-AUC** on the test set and looked great. Then an API response showed a company rated 99%
likely to fail *because one ratio was blank*. Firms with that blank went bankrupt 24.5% of the time, against 3.4% of the
rest, and a plain blank/not-blank flag scored as well as the ratio itself. The same column also contradicts two others in a
third of rows, almost all of them healthy firms. I cannot trust that signal to exist in a lender's own data, so I removed
the column and re-ran everything. On the same test set the score fell to **0.26**; averaged over many splits it is **0.38**.
Full story: [docs/INCIDENTS.md](docs/INCIDENTS.md).

## Results

**Test set** (2,065 companies, 99 bankrupt). Brackets are 95% bootstrap intervals.

| Model | PR-AUC | ROC-AUC | Recall at 50% precision | Brier | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Approve everyone | 0.048 | 0.500 | 0.000 | 0.046 | 0.952 |
| Logistic regression, tuned | 0.272 [0.19, 0.36] | 0.777 | 0.192 | 0.040 | 0.953 |
| **CatBoost, calibrated (shipped)** | **0.256 [0.19, 0.36]** | 0.819 | 0.172 | 0.041 | 0.952 |
| Soft vote of three boosters | 0.288 [0.21, 0.40] | 0.835 | 0.232 | 0.040 | 0.952 |

- **This one split understates the model.** Over 50 random re-splits of all 10,321 firms, CatBoost averages **0.382** (95% of
  splits between 0.314 and 0.455), about 8 times better than chance. See the table below.
- At the chosen threshold (0.183) it catches **33% of bankruptcies**, and **32% of its flags are right**. If a missed
  bankruptcy costs 5 times a wrongly declined firm, that is **19% cheaper than approving everyone** (399 vs 495).
- **This is the second time the test set was scored.** The first, with `Attr27` included, is in git history (commit `ef55325`, `reports/superseded/`).
  The fix came from training data only and lowered the score, so it was not a way of picking a better result.

![Precision-recall and reliability plots](reports/test_figures.png)

### Why the test split scored so low

The test score (0.256) was far below cross-validation (0.388), so I looked for the cause:

| Check | PR-AUC | Conclusion |
| --- | --- | --- |
| Nested CV | 0.372 | Tuning optimism explains very little |
| 100 re-splits of the non-test firms | 0.434, lowest 0.347 | Ordinary luck looked unlikely, so I checked the firms themselves |
| **50 re-splits of all firms** | **0.382**, lowest 0.281 | The published split is worse than all 50 |
| Same models, original test firms vs validation firms | 0.313 vs 0.478 | **The test split drew firms that are harder to predict** |

| Model, 50 re-splits of all firms | Mean PR-AUC | 95% of splits | Difference from CatBoost [95% CI] |
| --- | --- | --- | --- |
| Logistic regression | 0.330 | 0.254 to 0.389 | -0.052 [-0.102, -0.002] |
| **CatBoost** | **0.382** | 0.314 to 0.455 | - |
| Soft vote | 0.388 | 0.313 to 0.471 | +0.006 [-0.008, +0.021] |

Averaged this way, CatBoost does beat logistic regression, narrowly, and the ensemble still adds nothing measurable. The
settings were tuned on 60% of these firms, so the averages may be slightly high. This check used the test firms, so they are
no longer untouched data. No model or setting was changed because of it, and nothing should be tuned after it.

### What I tested, and what I found

| Question | Answer | Evidence (training-split CV) |
| --- | --- | --- |
| Does an ensemble beat the best single model? | **Not in CV** | Stacking 0.000 PR-AUC [-0.033, +0.032], soft vote -0.001 [-0.032, +0.029] vs CatBoost, 15 folds |
| Does SMOTE help? | **No** | PR-AUC is lower for all three boosters, 17% on average; each interval only just includes zero or is wide |
| Do class weights help? | **No** | -5% on average; clearly worse for LightGBM |
| Does parallel training save time? | **Yes, 18%** | Three boosters: 6.0 s → 4.9 ± 1.3 s. 5-fold CV: 3.1 s → 1.2 s (61%). 3 runs, 10-core Apple Silicon |
| Does calibration help? | **Yes** | Calibration error 0.021 → 0.004 with Platt scaling |

I chose CatBoost alone from the CV results, before scoring the test set. The soft vote then did slightly better on test
(gap [+0.007, +0.064]). I did not switch, because choosing a model by its test score defeats the purpose of a test set.
Over many re-splits that advantage disappears.

<details><summary>Cross-validation table for the single models</summary>

5-fold CV on the training split (6,192 companies), mean ± std.

| Model | PR-AUC | ROC-AUC | Recall at 50% precision | Brier | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Majority class | 0.048 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.046 ± 0.000 | 0.952 ± 0.000 |
| Logistic regression | 0.287 ± 0.047 | 0.801 ± 0.024 | 0.179 ± 0.069 | 0.040 ± 0.001 | 0.955 ± 0.002 |
| Logistic regression, tuned | 0.318 ± 0.038 | 0.808 ± 0.032 | 0.219 ± 0.072 | 0.039 ± 0.001 | 0.957 ± 0.002 |
| XGBoost, tuned | 0.338 ± 0.066 | 0.841 ± 0.012 | 0.230 ± 0.111 | 0.039 ± 0.002 | 0.954 ± 0.003 |
| LightGBM, tuned | 0.371 ± 0.062 | 0.847 ± 0.016 | 0.297 ± 0.078 | 0.037 ± 0.002 | 0.956 ± 0.002 |
| CatBoost, tuned | 0.388 ± 0.095 | 0.851 ± 0.029 | 0.304 ± 0.143 | 0.037 ± 0.003 | 0.958 ± 0.004 |

</details>

### Side study: is this common in credit data?

I built an audit that asks how well a model can predict default from *only which fields are blank*, and ran it on four
public sources. The Polish files are the exception (AUC 0.68 to 0.87). In the other three the signal is negligible (0.51 to
0.54). Method and results: [docs/MISSING_DATA_AUDIT.md](docs/MISSING_DATA_AUDIT.md).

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
docker build -t corporate-risk-model . && docker run -p 8000:8000 corporate-risk-model
curl -X POST localhost:8000/score -H 'content-type: application/json' -d @examples/risky_company.json
```

Reproduce every number above, from a clean checkout:

```bash
uv sync
uv run pytest -q
uv run python -m credit_risk.data        # download, clean, split
uv run python -m credit_risk.missing_audit   # do blank fields predict default? 8 files, 4 sources
uv run python -m credit_risk.baseline    # majority class and logistic regression
uv run python -m credit_risk.tune        # tune the single models
uv run python -m credit_risk.imbalance   # SMOTE vs class weights vs neither
uv run python -m credit_risk.ensemble    # soft vote and stacking vs the best single model
uv run python -m credit_risk.benchmark   # serial vs parallel training (run on an idle machine)
uv run python -m credit_risk.train       # calibrate, choose the threshold, save the model
uv run python -m credit_risk.evaluate --reproduce   # check the published test results
uv run python -m credit_risk.gap         # why test is below cross-validation (about 5 min)
uv run python -m credit_risk.gap --all-firms   # average over re-splits of every firm (about 2 min)
uv run python -m credit_risk.drift       # PSI against the dataset's other files
```

## Known limits

- **It misses most bankruptcies** (two in three at the shipped threshold). It can help order an analyst's queue; it cannot
  approve loans by itself. See the [model card](docs/MODEL_CARD.md).
- Polish companies from 2000 to 2013. It would need retraining and validation before use anywhere else.

## Roadmap

| Phase | Done when | Status |
| --- | --- | --- |
| 1. Data and baseline | Leak-free split; logistic-regression baseline scored | ✅ |
| 2. Single models | LightGBM, XGBoost, CatBoost tuned with CV on identical folds | ✅ |
| 3. Ensemble, SMOTE, thresholds | Each claim measured; threshold chosen on validation | ✅ |
| 4. Ship | Scoring API in Docker, model card, final numbers | ✅ |

Design decisions: [docs/DESIGN.md](docs/DESIGN.md) · Data: [UCI Polish Companies Bankruptcy](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data), CC BY 4.0.
