# Design note — Corporate Credit Risk Model

_One page. Updated as decisions change._

## Users
A credit analyst at a bank or NBFC who wants company financials turned into a bankruptcy-risk score and a decision.

## Dataset
**UCI Polish Companies Bankruptcy** ([page](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data)),
licence **CC BY 4.0**. 64 financial ratios per company; the target is bankruptcy within the forecast period.

- **File used:** `3year.arff` only (bankruptcy within 3 years). It is the largest of the five files.
- **Rows:** 10,503 raw → 10,416 without exact duplicates → **10,321** without near-copies. 493 bankrupt (4.8%).
- **Columns:** 63 of the 64 ratios. `Attr27` is removed because its blanks carried the model and its values are inconsistent (`INCIDENTS.md`, no. 2).
- **Splits:** stratified 60/20/20, seed 42: 6,192 train / 2,064 validation / 2,065 test. Hashes in `data/splits.json`.
- **Why not all ~43,000 rows.** The files have no firm ID, so combining them could put one firm in both train and test.
- **No dates**, so a time-based split is not possible.
- **No gender or age.** The fairness check compares outcomes by company size instead; see `MODEL_CARD.md`.

## Metrics
| Name | Definition |
| --- | --- |
| `pr_auc` | Average precision for the bankrupt class. **The primary metric.** No skill = 0.048 |
| `roc_auc` | Area under the ROC curve |
| `recall_at_p50` | Best recall while at least half of flagged firms truly go bankrupt |
| `brier` | Mean squared error of the predicted probability (lower is better) |
| `accuracy` | At threshold 0.5, shown only beside the majority-class baseline |

Model comparison uses 5-fold stratified CV on **train** (mean ± std across folds). Validation is for choosing the
threshold. Only the final evaluation script scores test. It ran twice: once before and once after `Attr27` was removed.

## Tuning
Random search, 15 candidates per model, by mean PR-AUC. Settings are chosen on one shuffle of the folds (seed 43) and
every model is then scored on another (seed 42). Both shuffles reuse the training rows, so the scores may still be
slightly optimistic; the test set gives the final answer. Models are compared by their fold-by-fold gap, because the
folds themselves vary a lot (only about 59 bankruptcies in each). Chosen settings are in `configs/tuned_params.json`.

## Architecture
`data.py` → experiments (`missing_audit`, `baseline`, `tune`, `imbalance`, `ensemble`, `benchmark`) → `train.py` → `artifacts/` →
`api.py` and `drift.py`. `evaluate.py` is the only code that scores the test split. Every step writes its config, seed,
data hash and metrics to `runs/`.

## Decisions from the experiments
- **Ship CatBoost alone.** Neither soft voting nor stacking beat it in CV. (Soft voting later did slightly better on test.)
- **No SMOTE.** It lowered PR-AUC for all three boosters. SMOTE needs imputed data, so an `imputed` arm separates the two
  effects: imputing costs about 1%, and SMOTE accounts for the rest of the 17% drop. Caveat: settings were tuned
  without SMOTE, which may favour the arm without it.
- **Threshold tuning cannot change PR-AUC**, which is computed over all thresholds. It is judged on cost instead.
- **Comparing models:** fold-by-fold differences with a Nadeau-Bengio corrected interval, because CV folds share training
  rows and an ordinary t-test would be over-confident.
- **The test firms were pooled once, on purpose.** The test score was so far below CV that one split could not be trusted, so
  `gap.py --all-firms` averages over 50 re-splits. The cost is that no untouched test set remains. The model is therefore
  frozen: any further tuning needs new data.
- **Calibration:** Platt, isotonic and none compared by cross-fitted log loss on train. Platt won.

## Options rejected and why
| Option | Why not |
| --- | --- |
| UCI Default of Credit Card Clients | Consumer credit, not corporate |
| UCI Taiwanese Bankruptcy | Only 6,819 firms, so few bankruptcies to learn from |
| Combining several Polish files to reach 20,000 rows | The same firm could be in train and test, with no ID to detect it |
| Imputing once before splitting | Leaks validation and test medians into training |
| `StandardScaler` for logistic regression | Ratios have outliers up to 1e6; a rank-based transform handles them |
| Optuna | Random search is enough for 5–7 settings, and adds no dependency |
| Reporting the search's own best score | It is graded on the folds that picked it, so it flatters the model |
| Switching to the soft vote after seeing test results | That would be tuning on the test set |
| Pickle for the saved model | Loading a pickle can run code; CatBoost's format plus JSON cannot, and JSON is reviewable |
| The `shap` package | CatBoost computes SHAP values itself, so the API needs one less dependency |
| Keeping the first of two near-copies | The file is sorted by class, so this would silently delete 24 bankruptcies |

## Scale assumed
A few thousand applications a day, one company per request. The model file is under 1 MB and is loaded once per process.

## Failure behaviour
- **Bad input:** unknown names, non-numbers and infinities return 422 and are never scored.
- **Too much missing data:** fewer than 32 of 63 ratios returns 422. Otherwise missing values are passed to the model.
- **Model file missing:** `/health` fails, so the container is marked unhealthy instead of serving wrong answers.

## Security
No secrets. The container runs as a non-root user. There is **no authentication**: put the API behind a gateway before
exposing it.

## Observability
Each request logs its ID, model version, probability, decision and number of missing ratios. The financials are never logged.
The response carries the same ID, so a questioned decision can be traced to its log line and model version.
