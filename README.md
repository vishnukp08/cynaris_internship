# Cynaris Solutions AI/ML Internship

Work log and deliverables for Internship ID: INT-02710 on branches `feat/aiml-W1-vishnu` (Week 1) and `feat/aiml-W2-vishnu` (Week 2).

## Week 1 Structure
- `w1d1-numpy/` - NumPy fundamentals
- `w1d2-pandas/` - Pandas data manipulation
- `w1d3-data_cleaning/` - Data cleaning and standardization
- `w1d4-eda/` - Exploratory Data Analysis
- `w1d5-data_visualization/` - Data visualization with Matplotlib and Seaborn

## Week 2 Structure
- `w2d1/` - Feature engineering basics
- `w2d2-feature_scaling&evaluation/` — Feature scaling, imputation, and selection (`KNNImputer`, `RobustScaler`, `SelectKBest`, baseline evaluation)
- `w2d3-model_selection&tuning/` — Model selection and hyperparameter tuning
- `w2d4-train_test_split&cross_validation/` — Leak-free train/test splitting, `ColumnTransformer` + `Ridge` pipeline, 5-fold cross-validation, and `pytest` checks
- `w2d5-ml_pipeline/` — End-to-end Titanic preprocessing pipeline (`ml_pipeline.py`, `tests/test_preprocess.py`, `artifacts/titanic_w2/`, `data/`, `screenshots/`)

## Setup
1. `python -m venv .venv`
2. `.\.venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt`

## Workflow
- **Checkout branch:** Switch to `feat/aiml-W2-vishnu` and pull latest changes (`git checkout feat/aiml-W2-vishnu`).
- **Run module:** Activate `.venv` and execute the day's script from the repo root (e.g., `python .\week_2\w2d5-ml_pipeline\ml_pipeline.py`).
- **CIA review:** Complete at least 2 CIA Full Stack Mentor Mode reviews (code quality, edge cases, and Git/artifact hygiene) before finalizing.
- **Verify outputs:** Confirm generated artifacts/charts/reports exist under `artifacts/` or `outputs/` and terminal evidence is saved in `screenshots/`.
- **Keep scope clean:** Keep all Week 2 scripts, outputs, and notes inside `week_2/` (leaving `week_1/` untouched), run `python -m pytest -q` before committing, and keep `.venv/` and untracked scratch files out of Git.
- **Commit & push:** Stage code and artifacts separately (keep `.venv/` ignored), make at least 2 descriptive commits, push to `origin/feat/aiml-W2-vishnu`, and update PR #4 (`feat/aiml-W2-vishnu` -> `main`).
