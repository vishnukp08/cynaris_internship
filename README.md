# Cynaris Solutions AI/ML Internship — Week 2

Work log and deliverables for Internship ID: INT-02710 on branch `feat/aiml-W2-vishnu`.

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
- Keep all Week 2 scripts, outputs, and notes inside `week_2/` (leaving `week_1/` untouched).
- Run `python -m pytest -q` before committing; keep `.venv` and untracked scratch files out of Git.
- Submit progress via Pull Request #4 (`feat/aiml-W2-vishnu` -> `main`).

