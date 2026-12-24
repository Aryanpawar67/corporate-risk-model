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
