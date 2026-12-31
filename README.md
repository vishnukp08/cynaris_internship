# W3D4 – Train Best Model & Model Card

Final candidate selection, full-dataset retraining, and model card deliverable for the **Sentiment Analysis with HuggingFace Transformers** practice project (Cynaris Solutions AI/ML Internship, `INT-02710`).

## Overview
This module reads `models/results.csv` (ranking `RandomForestClassifier` at `0.50` accuracy on `2026-12-30` ahead of `LogisticRegression` at `0.25` on `2026-12-29`), resolves `preprocessing/pipeline.py` from `w3d2-sentiment_baseline` via `sys.path` fallback, retrains `RandomForestClassifier` (`n_estimators=200`, `random_state=42`) on the full dataset, serializes the model to `models/best_model.pkl`, and writes `models/model_card.md`.

## Folder Structure
```text
w3d4-sentiment_baseline/
├── models/
│   ├── best_model.pkl            # Serialized RandomForestClassifier candidate (joblib)
│   ├── model_card.md             # Model metadata, dataset shape, score, and limitations
│   └── results.csv               # Experiment comparison log
├── project_task_day4.py          # Selection, retraining, serialization, and model card script
└── README.md                     # Module documentation
