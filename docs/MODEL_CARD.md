# Model card — corporate bankruptcy risk

| | |
| --- | --- |
| **Model** | CatBoost (587 trees, depth 5) with Platt calibration. Version `catboost-a675d91c` |
| **Output** | Probability of bankruptcy within 3 years, approve/decline, and up to 3 reasons |
| **Training data** | 6,192 Polish companies, 296 bankrupt (UCI, CC BY 4.0) |
| **Intended use** | Demonstration, and decision *support* for an analyst |
| **Not for** | Automatic declines, individuals, or companies outside the training population without revalidation |

## Performance
Test set (2,065 companies, 99 bankrupt): PR-AUC 0.256 [0.186, 0.355], ROC-AUC 0.819 [0.777, 0.861], Brier 0.041.
Calibration error 0.009. At threshold 0.183: precision 32%, recall 33%. PR-AUC is not clearly different from a tuned
logistic regression (0.272). That split drew unusually
hard firms: over 50 random re-splits of all firms the mean is **0.382** (95% of splits: 0.314 to 0.455), against 0.330 for
logistic regression.

## Threshold
Chosen on the validation split to minimise cost, with a missed bankruptcy costing 5 times a wrongly declined firm. That
ratio is an assumption. A lender should set its own, and it matters (validation split, 98 bankruptcies):

| Cost ratio | Threshold | Bankruptcies missed | False alarms |
| --- | --- | --- | --- |
| 5:1 (shipped) | 0.183 | 43 | 80 |
| 10:1 | 0.172 | 41 | 94 |
| 20:1 | 0.086 | 29 | 235 |

## Fairness by company size
The data has no protected attribute (firms, not people), so outcomes are compared by total assets, on the test set:

| Size quartile | Firms | Bankrupt | Approval rate | Good firms declined | Bankruptcies missed |
| --- | --- | --- | --- | --- | --- |
| Smallest | 517 | 27 | 94.6% | 4.1% | 70% |
| Small | 516 | 23 | 95.0% | 3.2% | 57% |
| Large | 516 | 32 | 93.8% | 4.8% | 72% |
| Largest | 516 | 17 | 96.9% | 2.0% | 65% |

There is no steady trend with size, although the largest firms are declined least often. Each group has only 17 to 32
bankruptcies, so the percentages are rough. Company size (`Attr29`) is itself a model input.

## Reason codes
SHAP contributions from CatBoost, in log-odds before calibration. They explain the model's score. They do not show that
changing a ratio would change the company's real risk.

## Monitoring
PSI on the 10 most important inputs and on the score. **Alert above 0.2**, watch from 0.1. On the dataset's other four files
the score stays below the alert (0.01 to 0.11), but sales growth (`Attr21`) drifts well over it (0.29 to 0.95). An alert
means investigate, and check performance once outcomes are known; it does not prove the model is worse.

## Known limits
- One country, 2000 to 2013, with no dates or firm IDs. A time-based test was not possible, so real-world performance is
  likely lower than the figures above.
- `Attr27` was removed because its blanks carried the model and its values are inconsistent (`INCIDENTS.md`). `Attr21` (sales growth) shows a milder
  version: 17.9% bankrupt when blank, 3.8% otherwise. It was kept because a firm can lack prior-year sales for real reasons
  and removing it changed little, but it needs checking against any new data source.
- Missing ratios carry signal here. If another lender's data is missing for different reasons, scores will shift.
