# W2D1 Notes & Self-Review

- Encoders & scalers: fit on X_train only; OneHotEncoder applied to track (handle_unknown="ignore"), OrdinalEncoder on ordered grade.
- Leakage check: dropped grade_ord from the main SelectKBest ranking (f_regression) because grade is derived from final_score.
- CIA reviews: 2 mentor reviews logged; fixed OneHotEncoder column mismatch and index alignment before pd.concat.
- Output evidence: scaling_before_after.png and terminal SelectKBest output verified.
