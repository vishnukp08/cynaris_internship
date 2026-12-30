# W3D3 – Decision Tree Rules & Feature Importances

Interpretable rule extraction and evaluation deliverable for the **Sentiment Analysis with HuggingFace Transformers** practice project (Cynaris Solutions AI/ML Internship, `INT-02710`).

## Overview
This module adds a shallow `DecisionTreeClassifier` (`max_depth=5`, `random_state=42`) on top of the Week 3 Day 2 preprocessing pipeline (`w3d2-sentiment_baseline/preprocessing/pipeline.py`), exports human-readable rules via `sklearn.tree.export_text`, plots the top 10 feature importances, and appends the accuracy result to `models/results.csv`.

## Folder Structure
```text
w3d3-sentiment_baseline/
├── data/
│   └── cleaned_dataset.csv       # Preprocessed sentiment dataset copied for local verification
├── models/
│   ├── decision_tree_rules.txt   # Exported decision tree rules (export_text)
│   ├── feature_importances.png   # Horizontal bar chart of top 10 feature importances
│   └── results.csv               # Evaluation log with decision_tree_max_depth_5 score
└── train_decision_tree.py        # Training, rule export, plotting, and results logging script
