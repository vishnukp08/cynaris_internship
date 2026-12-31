import importlib.util
from pathlib import Path
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

project_dir = Path(__file__).resolve().parent
pipeline_path = (
    project_dir.parent
    / 'w3d2-sentiment_baseline'
    / 'preprocessing'
    / 'pipeline.py'
)
spec = importlib.util.spec_from_file_location('w3d2_pipeline', pipeline_path)
pipeline_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline_mod)
preprocess = pipeline_mod.preprocess

models_dir = project_dir / 'models'
models_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(project_dir / 'data' / 'cleaned_dataset.csv')
X, y = preprocess(df, fit=False)

y_series = pd.Series(y)
can_stratify = len(y_series.value_counts()) > 1 and y_series.value_counts().min() >= 2
stratify = y if can_stratify else None

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=stratify
)

dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)

y_pred = dt.predict(X_test)
score = accuracy_score(y_test, y_pred)
print(f'Decision Tree accuracy: {score:.4f}')

feature_names = (
    list(X.columns) if hasattr(X, 'columns') else [f'f_{i}' for i in range(X.shape[1])]
)
rules = export_text(dt, feature_names=feature_names)
(models_dir / 'decision_tree_rules.txt').write_text(rules)

fi = pd.Series(dt.feature_importances_, index=feature_names).sort_values(ascending=False)
ax = fi.head(10).iloc[::-1].plot(kind='barh', figsize=(8, 5))
ax.set_xlabel('Feature importance')
ax.set_title('Top 10 Decision Tree Feature Importances')
plt.tight_layout()
plt.savefig(models_dir / 'feature_importances.png')
plt.close()

results_path = models_dir / 'results.csv'
row = pd.DataFrame([{
    'model': 'decision_tree_max_depth_5',
    'accuracy': round(score, 4),
    'test_size': len(y_test),
}])
row.to_csv(
    results_path,
    mode='a',
    header=not results_path.exists(),
    index=False,
)

print('Saved: models/decision_tree_rules.txt, models/feature_importances.png, models/results.csv')
