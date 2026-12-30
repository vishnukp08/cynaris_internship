# Cynaris Solutions AI/ML Internship

Work log and weekly submissions for Internship ID: INT-02710.

## Week 3 Structure
- `w3d1-linear_regression/` - Linear Regression, RidgeCV, LassoCV, evaluation metrics, and residual diagnostics
- `w3d2-logistic_regression&classification/` - Logistic Regression `C` sweep, `LinearRegression`/`Ridge`/`Lasso` comparison, `outputs/`, and `screenshots/`

## Setup
1. python -m venv .venv
2. .\.venv\Scripts\Activate.ps1
3. pip install -r requirements.txt

## Workflow
1. **Checkout branch:** Switch to `feat/aiml-W3-vishnu` and pull latest changes (`git checkout feat/aiml-W3-vishnu`).
2. **Run module:** Activate `.venv` and execute the day's script from the repo root (e.g., `python .\week_3\w3d1-linear_regression\linear_regression-scikit-learn.py`).
3. **CIA review:** Complete at least 2 CIA Full Stack Mentor Mode reviews (scaling/leakage checks, coefficient/residual validation, and Git/artifact hygiene) before finalizing.
4. **Verify outputs:** Confirm generated charts exist under `outputs/` and terminal evidence is saved in `screenshots/`.
5. **Commit & push:** Stage code and artifacts separately (keep `.venv/` ignored), make at least 2 descriptive commits, push to `origin/feat/aiml-W3-vishnu`, and update PR #5.
