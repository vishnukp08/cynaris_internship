# W1D4 EDA Report — Student Playground

## 5 Observations (verify with exact console output)
1. Shape is `20` rows by `9` columns; ID columns were excluded from `corr()` to avoid artificial correlations.
2. Top missingness columns: `{'student_id': {'missing': 0, 'pct': 0.0}, 'name': {'missing': 0, 'pct': 0.0}, 'age': {'missing': 0, 'pct': 0.0}}`.
3. Check `describe()` for `mean` vs `50%` gaps to spot right-skewed columns before scaling.
4. Inspect `correlation_heatmap.png` for pairs with `|r| > 0.7` (potential collinearity or leakage).
5. Check `top10_*.png` for casing mismatches, trailing spaces, or `<MISSING>` buckets.

## 200-Word Narrative Draft
This EDA pass inspected `Student Playground` (20 rows, 9 columns) using Pandas summaries, numeric histograms, correlation heatmaps, and top-10 category charts. Numeric features were filtered to exclude identifier columns so correlation estimates reflect genuine relationships rather than row ordering. Suspicious items to audit before modelling include missing-value concentrations, extreme tails where `max` diverges sharply from the median, and noisy text categories that can fragment one-hot encoding. Next fixes include fitting imputation strictly inside cross-validation folds, standardizing string casing and whitespace, applying log or quantile transforms to heavily skewed features, and dropping redundant or leakage-prone columns prior to training.