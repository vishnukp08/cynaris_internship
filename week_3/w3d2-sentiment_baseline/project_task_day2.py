from datetime import date
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from preprocessing.pipeline import preprocess

df = pd.read_csv(ROOT / 'data' / 'cleaned_dataset.csv')

# First run creates preprocessing/tfidf_vectorizer.joblib; switch to fit=False after that if desired
X, y = preprocess(df, fit=True)

if isinstance(X, pd.DataFrame):
    feature_names = list(X.columns)
    X_values = X
else:
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    X_values = pd.DataFrame(X, columns=feature_names, index=df.index)

stratify_y = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(
    X_values, y, test_size=0.2, random_state=42, stratify=stratify_y
)

# Step 1: Train classifier (swap to GradientBoostingClassifier if you want to compare)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

test_preds = model.predict(X_test)
score = accuracy_score(y_test, test_preds)
print(f'RandomForest accuracy: {score:.4f}')

# Step 2: Compare against baseline in models/results.csv
results_path = ROOT / 'models' / 'results.csv'
results_path.parent.mkdir(parents=True, exist_ok=True)

results = pd.DataFrame(columns=['model_name', 'metric_name', 'score', 'date'])
baseline_score = None

if results_path.exists() and results_path.stat().st_size > 0:
    results = pd.read_csv(results_path)
    baseline_rows = results[results['metric_name'] == 'accuracy']
    if not baseline_rows.empty:
        baseline_score = float(baseline_rows.iloc[-1]['score'])

if baseline_score is not None:
    delta = score - baseline_score
    print(f'Baseline accuracy: {baseline_score:.4f} | Delta: {delta:+.4f}')
else:
    print('No existing accuracy baseline found in models/results.csv.')

# Step 3: Top 5 features
fi = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
print('\nTop 5 features:')
print(fi.head())

# Step 4: Save predictions to data/scored_records.csv
scored_path = ROOT / 'data' / 'scored_records.csv'
scored_path.parent.mkdir(parents=True, exist_ok=True)

all_preds = model.predict(X_values)
scored_df = df.loc[X_values.index].copy()
scored_df['predicted_label'] = all_preds
if hasattr(model, 'predict_proba'):
    probs = model.predict_proba(X_values)
    scored_df['predicted_confidence'] = np.max(probs, axis=1)
scored_df.to_csv(scored_path, index=False)
print(f'\nSaved predictions to {scored_path}')

# Step 5: Append new row to models/results.csv
new_row = pd.DataFrame([{
    'model_name': 'RandomForestClassifier',
    'metric_name': 'accuracy',
    'score': round(float(score), 4),
    'date': date.today().isoformat(),
}])
results = pd.concat([results, new_row], ignore_index=True)
results.to_csv(results_path, index=False)
