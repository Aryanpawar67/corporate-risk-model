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

## Architecture
`data.py` (download, clean, split) → `baseline.py` (CV on fixed folds) → `runs/` (config, seed, data hash, metrics).
Imputation and scaling live inside the pipeline, so they are refitted in each training fold.

## Options rejected and why
| Option | Why not |
| --- | --- |
| UCI Default of Credit Card Clients | Consumer credit, not corporate |
| UCI Taiwanese Bankruptcy | Only 6,819 firms, so few bankruptcies to learn from |
| Combining several Polish files to reach 20,000 rows | The same firm could be in train and test, with no ID to detect it |
| Imputing once before splitting | Leaks validation and test medians into training |
| `StandardScaler` for logistic regression | Ratios have outliers up to 1e6; a rank-based transform handles them |
| Keeping the first of two near-copies | The file is sorted by class, so this would silently delete 24 bankruptcies |

## Still to write
Scale, failure behaviour, security and observability, once the API exists (phase 4).
