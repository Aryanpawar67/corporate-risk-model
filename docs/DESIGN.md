# Design note — Corporate Credit Risk Model

_One page. Updated as decisions change._

## Users
A credit analyst at a bank or NBFC who wants company financials turned into a bankruptcy-risk score and a decision.

## Dataset
**UCI Polish Companies Bankruptcy** ([page](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data)),
licence **CC BY 4.0**. 64 financial ratios per company; the target is bankruptcy within the forecast period.

- **File used:** `3year.arff` only (bankruptcy within 3 years). It is the largest of the five files.
- **Rows:** 10,503 raw → 10,416 without exact duplicates → **10,321** without near-copies. 493 bankrupt (4.8%).
- **Splits:** stratified 60/20/20, seed 42: 6,192 train / 2,064 validation / 2,065 test. Hashes in `data/splits.json`.
- **Why not all ~43,000 rows.** The files have no firm ID, so combining them could put one firm in both train and test.
- **No dates**, so a time-based split is not possible.
- **No gender or age.** The fairness check (phase 4) will compare approval rates by company size instead.

## Metrics
| Name | Definition |
| --- | --- |
| `pr_auc` | Average precision for the bankrupt class. **The primary metric.** No skill = 0.048 |
| `roc_auc` | Area under the ROC curve |
| `recall_at_p50` | Best recall while at least half of flagged firms truly go bankrupt |
| `brier` | Mean squared error of the predicted probability (lower is better) |
| `accuracy` | At threshold 0.5, shown only beside the majority-class baseline |

Model comparison uses 5-fold stratified CV on **train** (mean ± std across folds). Validation is for choosing the
threshold. Test is scored once, by the final evaluation script.

## Tuning
Random search, 15 candidates per model, by mean PR-AUC. Settings are chosen on one shuffle of the folds (seed 43) and
every model is then scored on another (seed 42). Both shuffles reuse the training rows, so the scores may still be
slightly optimistic; the test set gives the final answer. Models are compared by their fold-by-fold gap, because the
folds themselves vary a lot (only about 59 bankruptcies in each). Chosen settings are in `configs/tuned_params.json`.

## Architecture
`data.py` (download, clean, split) → `baseline.py` (CV on fixed folds) → `tune.py` (settings from `models.py`)
→ `runs/` (config, seed, data hash, metrics).
Imputation and scaling live inside the pipeline, so they are refitted in each training fold.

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
| Keeping the first of two near-copies | The file is sorted by class, so this would silently delete 24 bankruptcies |

## Still to write
Scale, failure behaviour, security and observability, once the API exists (phase 4).
