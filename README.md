# W3D5 – Design Enhancement Plan

Enhancement planning deliverable for the **Sentiment Analysis with HuggingFace Transformers** practice project (Cynaris Solutions AI/ML Internship, `INT-02710`) ahead of Week 4 fine-tuning and mentor sign-off.

## Overview
This module contains the completed `docs/enhancement_plan.md` outlining the Week 4 upgrade path from the tabular/TF-IDF baseline (`RandomForestClassifier` at `0.50` accuracy on `2026-12-30` vs. `LogisticRegression` at `0.25` on `2026-12-29` in `models/results.csv`) to a fine-tuned HuggingFace Transformer (`distilbert-base-uncased` or `roberta-base`) on a custom e-commerce reviews dataset. It documents the goal, technique, conservative target metric lift, 3 time-estimated implementation steps (< 2 hours each), new dependencies, files to modify, and risk/fallback strategy.

## Folder Structure
```text
w3d5-sentiment_baseline/
├── docs/
│   └── enhancement_plan.md       # Filled-in Week 4 enhancement plan for mentor review
├── project_task_day5.py          # Template generator script (optional)
└── README.md                     # Module documentation
