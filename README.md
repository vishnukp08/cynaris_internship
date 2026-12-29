# W3D1 – Sentiment Analysis Baseline

Baseline model deliverable for the **Sentiment Analysis with HuggingFace Transformers** practice project (Cynaris Solutions AI/ML Internship, `INT-02710`)[cite: 1].

## Overview
This module establishes a simple scikit-learn baseline (`LogisticRegression` with a `LinearRegression` fallback) on a preprocessed sentiment dataset before moving on to transformer-based models[cite: 1].

## Folder Structure
```text
w3d1-sentiment_baseline/
├── data/
│   └── cleaned_dataset.csv       # 20-row sample sentiment dataset for pipeline testing
├── models/
│   ├── linear_predictions.csv    # Test-set actuals vs predictions (with probabilities if applicable)
│   └── results.csv               # Baseline metric log (model_name, metric_name, score, date)
├── preprocessing/
│   └── pipeline.py               # TF-IDF text vectorization and target separation
└── project_task_day1.py          # Baseline training, evaluation, and export script
