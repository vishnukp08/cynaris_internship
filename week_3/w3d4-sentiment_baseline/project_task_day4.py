from pathlib import Path
import sys
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]        # ...\CynarisInternship
TASK_DIR = Path(__file__).resolve().parent              # ...\week_3\w3d4-sentiment_baseline
SHARED_DIR = REPO_ROOT / 'week_3' / 'w3d2-sentiment_baseline'

# Reuse preprocessing from w3d2 (or swap to w3d1 if that's your canonical copy)
sys.path.insert(0, str(SHARED_DIR))
from preprocessing.pipeline import preprocess

results_path = TASK_DIR / 'models' / 'results.csv'
if not results_path.exists():
    results_path = SHARED_DIR / 'models' / 'results.csv'

data_path = TASK_DIR / 'data' / 'cleaned_dataset.csv'
if not data_path.exists():
    data_path = SHARED_DIR / 'data' / 'cleaned_dataset.csv'

models_dir = TASK_DIR / 'models'
models_dir.mkdir(parents=True, exist_ok=True)

results = pd.read_csv(results_path)
print('All results:')
print(results.sort_values('score', ascending=False))

df = pd.read_csv(data_path)
X, y = preprocess(df, fit=False)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y)

joblib.dump(model, models_dir / 'best_model.pkl')
print(f"Saved: {models_dir / 'best_model.pkl'}")

model_card = f"""# Model Card

## Model
RandomForest Classifier (best of baseline + tree experiments)

## Training Data
- File: {data_path.relative_to(REPO_ROOT)}
- Features: {X.shape[1]}
- Rows: {X.shape[0]}

## Performance
See {results_path.relative_to(REPO_ROOT)} for all experiment scores.

## Limitations
- Trained on sample data only — retrain before production
- No fairness analysis performed yet
"""
(models_dir / 'model_card.md').write_text(model_card, encoding='utf-8')
print(f"Saved: {models_dir / 'model_card.md'}")
