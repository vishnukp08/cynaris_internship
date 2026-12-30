# W3D2 – Random Forest Sentiment Classifier

Classification and scoring deliverable for the **Sentiment Analysis with HuggingFace Transformers** practice project (Cynaris Solutions AI/ML Internship, `INT-02710`).

## Overview
This module improves on the Week 3 Day 1 `LogisticRegression` baseline by training a `RandomForestClassifier` (`n_estimators=100`, `random_state=42`, with `GradientBoostingClassifier` import ready), comparing accuracy against `models/results.csv`, printing the top 5 `feature_importances_`, exporting scored records with confidence values, and appending the new evaluation row.

## Folder Structure
```text
w3d2-sentiment_baseline/
├── data/
│   ├── cleaned_dataset.csv       # Preprocessed sentiment dataset for local verification
│   └── scored_records.csv        # Records with predicted_label and predicted_confidence
├── models/
│   └── results.csv               # Evaluation log (model_name, metric_name, score, date)
├── preprocessing/
│   ├── pipeline.py               # Persistent TF-IDF preprocessing (joblib save/load)
│   └── tfidf_vectorizer.joblib   # Saved vectorizer artifact generated when fit=True
└── project_task_day2.py          # Training, baseline comparison, feature importances, and export script
