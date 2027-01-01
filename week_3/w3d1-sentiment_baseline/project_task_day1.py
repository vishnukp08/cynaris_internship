from datetime import date
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

sys.path.insert(0, ".")
from preprocessing.pipeline import preprocess

# 1. Load and preprocess data
df = pd.read_csv("data/cleaned_dataset.csv")
X, y = preprocess(df, fit=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Train baseline (classification first for sentiment, fallback to regression)
try:
    model_name = "LogisticRegression"
    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    score = accuracy_score(y_test, preds)
    metric_name = "accuracy"
except Exception:
    model_name = "LinearRegression"
    model = LinearRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    score = root_mean_squared_error(y_test, preds)
    metric_name = "rmse"

# 3. Print metric + 5-row sample
print(f"Baseline {metric_name}: {score:.4f}")
sample_df = pd.DataFrame({"actual": y_test, "prediction": preds}).head(5)
print("\nSample predictions vs actuals:")
print(sample_df.to_string(index=False))

# 4 & 5. Save deliverables
os.makedirs("models", exist_ok=True)

preds_df = pd.DataFrame({
    "actual": y_test,
    "prediction": preds,
})
if hasattr(model, "predict_proba"):
    probs = model.predict_proba(X_test)
    if probs.shape[1] == 2:
        preds_df["prob_positive"] = probs[:, 1]

preds_df.to_csv("models/linear_predictions.csv", index=False)

results_df = pd.DataFrame([{
    "model_name": model_name,
    "metric_name": metric_name,
    "score": round(float(score), 4),
    "date": date.today().isoformat(),
}])
results_df.to_csv("models/results.csv", index=False)
