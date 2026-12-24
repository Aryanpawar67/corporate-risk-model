# Do blank fields predict default in public credit data?

**Short answer: strongly in the Polish bankruptcy data, and barely at all in the three other sources tested.**
Reproduce with `uv run python -m credit_risk.missing_audit` (about a minute on 10 cores).

## Method
| Check | Question |
| --- | --- |
| Joint signal | How well do blanks *alone* predict default? 5-fold CV AUC, against the best of 30 label shuffles |
| Reliance | How much PR-AUC does a LightGBM model lose when blanks are filled with random real values? |
| Arithmetic | Is a blank explained by a known rule, such as dividing by zero? |
| Contradiction | Do related columns disagree, and does that track the outcome? |

A signal counts only if blanks alone reach 0.55 AUC and beat every shuffle. A contradiction counts if it affects at least 1%
of rows and their default rate differs at least twofold (p < 0.01). Thresholds were set before opening any non-Polish data.
The audit never says "leak", because it cannot prove one.

Blanks are filled with random real values, not the median: a tree can split on the exact median, so it still sees them.

## Results
| Dataset | Rows | Blanks-only AUC (best shuffle) | Best single column | PR-AUC with → without blanks [95% CI of change] | Contradictory rows: default rate vs rest | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Polish 1year | 6,882 | **0.873** (0.531) | 0.707 | 0.780 → 0.620 [-0.333, +0.012] | 41.9% of rows: 0.1% vs 6.7% | contradictory |
| Polish 2year | 10,001 | **0.677** (0.544) | 0.661 | 0.706 → 0.522 [-0.282, -0.086] | 31.5%: 1.8% vs 5.0% | contradictory |
| Polish 3year (train split) | 6,192 | **0.736** (0.540) | 0.644 | 0.679 → 0.467 [-0.293, -0.131] | 30.8%: 0.2% vs 6.8% | contradictory |
| Polish 4year | 9,623 | **0.709** (0.523) | 0.624 | 0.743 → 0.524 [-0.322, -0.116] | 31.3%: 0.3% vs 7.6% | contradictory |
| Polish 5year | 5,789 | **0.714** (0.516) | 0.626 | 0.811 → 0.619 [-0.260, -0.125] | 37.5%: 0.7% vs 10.8% | contradictory |
| GastonSTAT | 4,454 | 0.505 (0.503) | 0.506 | 0.669 → 0.662 [-0.021, +0.008] | no rule | no signal |
| PAKDD 2010 | 50,000 | 0.543 (0.508) | 0.526 | 0.357 → 0.354 [-0.013, +0.005] | no rule | no signal |
| Lending Club (cleaned) | 150,000 | 0.511 (0.501) | 0.512 | 0.378 → 0.376 [-0.004, +0.001] | 0.2%: 16.6% vs 20.2% | no signal |

## What this shows
- **Scores on the Polish data depend heavily on blanks.** Hiding them cuts PR-AUC by 0.16 to 0.22. Results published on this
  dataset should be read with that in mind.
- **Checking one column at a time is not enough.** The best single column in `1year` reaches 0.707, but all blanks together
  reach 0.873.
- **"Division by zero" is only half the story.** It explains every blank in `Attr27`. But in about a third of rows, `Attr27`
  has a value while two other columns say its denominator is zero, and those firms almost never go bankrupt.
- **It is not a general problem in the data tested.** PAKDD's and Lending Club's blanks beat every shuffle, but are too weak
  to matter.

## Limits
- The five Polish files share one source, so this is four sources, not eight. South German Credit was checked and has no blanks.
- The Lending Club file was already cleaned by someone else, which may have removed informative blanks.
- The cause of the Polish contradictions is unknown. `Attr11` includes extraordinary items, so the comparison is not exact,
  though the two calculations agree within 2% for 96% of firms where both are non-zero.

## Prior work
- Mattsson and Steinert (2017, University of Gothenburg) showed that blanks alone predict bankruptcy in the Polish data.
- PaMIR (arXiv 2610.03259) checks blanks one column at a time and treats the `Attr27` signal as legitimate.
- What this adds: the joint check across sources, the contradiction between columns, and the random-fill reliance test. I did
  a short literature search, not a full review.

## Licences
Polish data: CC BY 4.0. The other three state no licence, so they are downloaded for analysis and never redistributed.
