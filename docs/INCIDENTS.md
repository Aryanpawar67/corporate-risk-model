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

## 2. A blank field was leaking the outcome, and more than doubled the test score
- **Date:** 2026-12-25
- **What broke:** The finished model scored 0.618 PR-AUC on test. Most of that came from one column, `Attr27` (operating
  profit / financial expenses), and specifically from whether it was *blank*.
- **How I found it:** I read a real API response. A company was rated 99.4% likely to fail, and the top reason was a missing
  value contributing +5.9 log-odds. No metric or test had flagged it.
- **Evidence** (training split, `python -m credit_risk.leakage`): among firms with zero financial expenses, 24.5% of the 412
  with a blank went bankrupt, against 0.2% of the 1,910 with a value. Replacing the column with a plain blank/not-blank flag
  scored the same as the real column (0.679); removing it scored 0.377.
- **Root cause:** Firms that look alike financially were recorded differently, in a way that tracks the outcome. My best
  guess is that bankrupt and healthy firms were collected or processed separately; I cannot confirm that. Either way, a
  lender's own data would not carry this pattern.
- **What I changed:** Removed the column, re-ran every experiment and retrained. Test PR-AUC went from 0.618 to **0.256**.
  The old results are kept in `reports/superseded/`. This meant scoring the test set a second time, which is disclosed in
  the README.
- **How I'd catch it sooner next time:** Audit blanks against the outcome before modelling, and be suspicious when one column
  carries a model. The clue was there in phase 2: untuned boosters beat logistic regression by a surprising margin.
