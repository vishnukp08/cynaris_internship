from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text


def safe_export_text(estimator: object, feature_names: list[str]) -> str:
    """Export readable rules for a fitted DecisionTreeClassifier or RandomForestClassifier."""
    target = estimator
    if isinstance(target, Pipeline):
        target = target.steps[-1][1]
    if isinstance(target, RandomForestClassifier):
        if not hasattr(target, "estimators_") or not target.estimators_:
            raise ValueError("RandomForestClassifier must be fitted before exporting rules.")
        target = target.estimators_[0]
    if not isinstance(target, DecisionTreeClassifier) or not hasattr(target, "tree_"):
        raise TypeError(
            "export_text requires a fitted DecisionTreeClassifier or RandomForestClassifier."
        )
    return export_text(target, feature_names=feature_names)


def safe_classification_report(
    y_true: pd.Series,
    y_pred: pd.Series,
    target_names: list[str] | None = None,
) -> str:
    """Render a classification report without zero-division warnings."""
    return classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        zero_division=0,
    )


def get_importances(estimator: object, feature_names: list[str]) -> tuple[list[str], list[float]]:
    """Return (feature_names, importances) with guards for Pipelines and ensembles."""
    target = estimator
    if isinstance(target, Pipeline):
        if len(target.steps) > 1 and target.steps[0][1].__class__.__name__ == "ColumnTransformer":
            raise ValueError("Use get_feature_names_out() for ColumnTransformer pipelines.")
        target = target.steps[-1][1]

    if not hasattr(target, "feature_importances_"):
        raise AttributeError(f"{type(target).__name__} does not expose feature_importances_.")

    importances = list(target.feature_importances_)
    if len(feature_names) != len(importances):
        raise ValueError("feature_names length does not match estimator feature_importances_.")
    return feature_names, importances


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_iris()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")
    classes = list(data.target_names)
    feature_names = list(data.feature_names)

    print("Iris Dataset Overview")
    print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}")
    print(f"Classes: {classes}")
    print("\nFeature stats:")
    print(X.describe().round(2))

    # 1. Stratified hold-out split (kept untouched until final test evaluation)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 2. Fair Cartesian grid search over criterion, depth, leaf, and split constraints
    param_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [1, 2, 3, 5, None],
        "min_samples_leaf": [2, 5],
        "min_samples_split": [2, 10],
    }
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    best_tree = grid.best_estimator_
    print("\n--- Best Decision Tree (CV on train only) ---")
    print(f"Best params: {grid.best_params_}")
    print(f"CV accuracy: {grid.best_score_:.3f}")
    print(f"Train accuracy: {accuracy_score(y_train, best_tree.predict(X_train)):.3f}")

    # 3. Decision rules & guarded feature importances
    print("\n--- Decision Rules ---")
    print(safe_export_text(best_tree, feature_names))

    feat_names, importances = get_importances(best_tree, feature_names)
    print("--- Feature Importances (Decision Tree) ---")
    for feat, imp in sorted(zip(feat_names, importances), key=lambda x: -x[1]):
        bar = "#" * int(round(imp * 40))
        print(f"  {feat:28s} {imp:.4f} {bar}")

    # 4. Random Forest baseline comparison
    rf = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    ).fit(X_train, y_train)

    tree_pred = best_tree.predict(X_test)
    rf_pred = rf.predict(X_test)

    print("\n--- Final Hold-Out Test Evaluation ---")
    print(f"DecisionTree test accuracy: {accuracy_score(y_test, tree_pred):.3f}")
    print(safe_classification_report(y_test, tree_pred, target_names=classes))
    print(f"RandomForest test accuracy: {accuracy_score(y_test, rf_pred):.3f}")
    print(safe_classification_report(y_test, rf_pred, target_names=classes))

    # 5. Save feature-importance comparison artifact
    rf_names, rf_imp = get_importances(rf, feature_names)
    df_imp = pd.DataFrame(
        {
            "feature": feature_names,
            "decision_tree": importances,
            "random_forest": dict(zip(rf_names, rf_imp)).values(),
        }
    ).set_index("feature")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    df_imp.sort_values("random_forest").plot(kind="barh", ax=ax)
    ax.set_title("Iris Feature Importances: Tuned Tree vs Random Forest")
    ax.set_xlabel("Gini Importance")
    fig.tight_layout()
    fig.savefig(out_dir / "iris_feature_importances.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
