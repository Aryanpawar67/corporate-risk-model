# Incident log

## Template
- **Date:**
- **What broke:**
- **How I found it:**
- **Root cause:**
- **What I changed:**
- **How I'd catch it sooner next time:**

## 1. Copies of the same financial statement survived deduplication
- **Date:** 2026-12-25
- **What broke:** The first split dropped only exact duplicates (87 rows). Another 95 rows were near-copies of a
  different row, so the same statement could land in both train and test.
- **How I found it:** Counted identical non-zero values between every pair of rows. Unrelated firms rarely share more
  than 5 of 64; 95 pairs shared 16 or more, many over 55.
- **Root cause:** `drop_duplicates()` misses a row if even one ratio differs. 24 of the 95 pairs also had opposite labels.
- **What I changed:** `clean()` groups rows sharing 16+ values and keeps one, preferring the bankrupt label.
- **Effect:** Logistic regression CV PR-AUC went from 0.365 ± 0.038 to 0.388 ± 0.072. That is within fold noise, so
  there is no evidence the copies had inflated the score.
- **How I'd catch it sooner next time:** Check for near-duplicates before the first split, not only exact ones.

## 2. A blank field carried the model, and more than doubled the test score
- **Date:** 2026-12-25
- **What broke:** The finished model scored 0.618 PR-AUC on test. Most of that came from one column, `Attr27` (operating
  profit / financial expenses), and specifically from whether it was *blank*.
- **How I found it:** I read a real API response. A company was rated 99.4% likely to fail, and the top reason was a missing
  value contributing +5.9 log-odds. No metric or test had flagged it.
- **Evidence** (training split, `python -m credit_risk.missing_audit`):
  - 24.5% of the 412 firms with a blank went bankrupt, against 3.4% of the rest.
  - Replacing the column with a plain blank/not-blank flag scored the same (0.679). Removing it scored 0.377.
  - Financial expenses can be worked out from `Attr27` or from `Attr11 - Attr18`. They agree within 2% for 96% of firms
    where both are non-zero. But for 1,910 firms the sums say zero while `Attr27` implies a median of 13% of assets. Only
    0.2% of those contradictory rows went bankrupt.
- **Root cause:** Not proven. The blanks themselves are consistent with dividing by zero, so they may be partly a real
  signal. The contradictions show that this column was not produced the same way for every firm, and that the difference
  tracks the outcome. That is enough to distrust it.
- **Prior work:** Mattsson and Steinert (2017, University of Gothenburg) reported the same imbalance in this dataset. PaMIR
  (arXiv 2610.03259) saw it too, but classed it as a legitimate property of the data.
- **Correction, same day:** I first wrote that firms with zero expenses were "recorded differently" depending on outcome.
  That was wrong: the filled-in firms do not have zero expenses according to `Attr27`. I found this by testing the claim.
- **What I changed:** Removed the column, re-ran every experiment and retrained. Test PR-AUC went from 0.618 to **0.256**.
  The old results are in git history (commit `ef55325`, `reports/superseded/`). This meant scoring the test set a second time, which is disclosed in
  the README.
- **How I'd catch it sooner next time:** Audit blanks against the outcome before modelling, and be suspicious when one column
  carries a model. The clue was there in phase 2: untuned boosters beat logistic regression by a surprising margin.
