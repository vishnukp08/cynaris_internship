# Cynaris Solutions AI/ML Internship

Work log and weekly submissions for Internship ID: INT-02710.

## Week 3 Structure
- `w3d1-linear_regression/` - Linear Regression, RidgeCV, LassoCV, evaluation metrics, and residual diagnostics
- `w3d2-logistic_regression&classification/` - Logistic Regression `C` sweep, `LinearRegression`/`Ridge`/`Lasso` comparison, `outputs/`, and `screenshots/`
- `w3d3-decision_tree&random_forest/` - Guarded Iris Decision Tree (`GridSearchCV` + `StratifiedKFold`), Random Forest comparison, feature importance chart (`outputs/`), and `screenshots/`
- `w3d4-svm&knn/` - Leak-free Random Forest depth/`n_estimators` study (`oob_score`), permutation vs. MDI importance audit, correlation-based redundancy check, scaled `SVC`/`KNN` baselines, `outputs/`, and `screenshots/`
- `w3d5-hyperparameter_tuning/` - Wine dataset hyperparameter tuning (`GridSearchCV` for SVM, `RandomizedSearchCV` for KNN), shared `StratifiedKFold`, `CalibratedClassifierCV` migration, `nested_svm_score()` debiasing, confusion-matrix error analysis, `test_tuning.py`, and `screenshots/`

## Setup
1. `python -m venv .venv`
2. `.\.venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt`

## Workflow
1. **Checkout branch:** Switch to `feat/aiml-W3-vishnu` and pull latest changes (`git checkout feat/aiml-W3-vishnu`).
2. **Run module:** Activate `.venv` and execute the day's script from the repo root (e.g., `python .\week_3\w3d5-hyperparameter_tuning\w3d5_tuning.py` and `pytest .\week_3\w3d5-hyperparameter_tuning\test_tuning.py`).
3. **CIA review:** Complete at least 2 CIA Full Stack Mentor Mode reviews (scaling/leakage checks, CV/metric scoring, feature-importance/model-selection validation, and Git/artifact hygiene) before finalizing.
4. **Verify outputs:** Confirm generated CSVs/charts exist under `outputs/` and terminal evidence is saved in `screenshots/`.
5. **Commit & push:** Stage code and artifacts separately (keep `.venv/` ignored), make at least 2 descriptive commits, push with `git push origin HEAD:feat/aiml-W3-vishnu`, and update PR #5.
