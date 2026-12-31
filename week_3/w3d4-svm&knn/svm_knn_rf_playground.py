from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def main() -> None:
    # 1. Generate dataset & split FIRST (stratified to preserve class balance)
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        n_classes=2,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    feat_names = [f"feature_{i}" for i in range(X.shape[1])]

    # 2. Decision Tree vs Random Forest (unbounded & max_depth=5)
    # Note: cross_val_score clones/fits per fold; no prior fit on X_train.
    tree_configs = {
        "DT (unbounded)": DecisionTreeClassifier(random_state=42),
        "RF-100 (unbounded)": RandomForestClassifier(
            n_estimators=100, oob_score=True, random_state=42, n_jobs=-1
        ),
        "DT (max_depth=5)": DecisionTreeClassifier(max_depth=5, random_state=42),
        "RF-100 (max_depth=5)": RandomForestClassifier(
            max_depth=5, n_estimators=100, oob_score=True, random_state=42, n_jobs=-1
        ),
    }

    print("─── Decision Tree vs Random Forest (balanced_accuracy) ───")
    print(f"{'Model':22s} {'Train':>8} {'Test':>8} {'CV-5(train)':>12} {'OOB':>8}")
    for name, model in tree_configs.items():
        cv_scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="balanced_accuracy", n_jobs=-1
        )
        model.fit(X_train, y_train)
        train_bal = balanced_accuracy_score(y_train, model.predict(X_train))
        test_bal = balanced_accuracy_score(y_test, model.predict(X_test))
        oob = f"{model.oob_score_:.4f}" if hasattr(model, "oob_score_") else "   n/a"
        print(
            f"{name:22s} {train_bal:8.4f} {test_bal:8.4f} "
            f"{cv_scores.mean():12.4f} {oob:>8}"
        )

    # 3. Effect of n_estimators (including 500)
    print("\n─── Impact of n_estimators (CV-5 & Test balanced_accuracy) ─")
    for n in [5, 10, 25, 50, 100, 200, 500]:
        rf_n = RandomForestClassifier(
            n_estimators=n, random_state=42, n_jobs=-1
        )
        cv_n = cross_val_score(
            rf_n, X_train, y_train, cv=cv, scoring="balanced_accuracy", n_jobs=-1
        ).mean()
        rf_n.fit(X_train, y_train)
        test_n = balanced_accuracy_score(y_test, rf_n.predict(X_test))
        print(f"  n_estimators={n:3d}  cv_bal_acc={cv_n:.4f}  test_bal_acc={test_n:.4f}")

    # 4. Feature importance: MDI vs Permutation Importance (held-out X_test)
    rf_ref = RandomForestClassifier(
        n_estimators=500, oob_score=True, random_state=42, n_jobs=-1
    ).fit(X_train, y_train)

    perm = permutation_importance(
        rf_ref,
        X_test,
        y_test,
        scoring="balanced_accuracy",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )

    imp_df = pd.DataFrame(
        {
            "feature": feat_names,
            "mdi": rf_ref.feature_importances_,
            "perm_mean": perm.importances_mean,
            "perm_std": perm.importances_std,
        }
    ).sort_values("perm_mean", ascending=False)

    print("\n─── Top 10 Features (Permutation vs MDI) ────────────────")
    print(imp_df.head(10).to_string(index=False))

    # 5. Redundancy & per-column permutation drop check (no hard-coded column indices)
    corr = np.corrcoef(X_test, rowvar=False)
    np.fill_diagonal(corr, 0.0)
    high_corr_pairs = int(np.sum(np.abs(corr) > 0.7) // 2)

    base_bal = balanced_accuracy_score(y_test, rf_ref.predict(X_test))
    rng = np.random.default_rng(42)
    drops = []
    for col in range(X_test.shape[1]):
        X_perm = X_test.copy()
        X_perm[:, col] = rng.permutation(X_perm[:, col])
        drops.append(base_bal - balanced_accuracy_score(y_test, rf_ref.predict(X_perm)))

    print("\n─── Redundancy & Permutation Stability Check ────────────")
    print(f"  High-correlation pairs (|r| > 0.7) on X_test: {high_corr_pairs}")
    print(
        f"  Per-column balanced_accuracy drop: "
        f"mean={np.mean(drops):.4f}, std={np.std(drops):.4f}"
    )

    # 6. Scaled SVM & KNN baselines inside explicit Pipelines
    baselines = {
        "KNN (k=7, scaled)": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=7)
        ),
        "SVC (RBF, scaled)": make_pipeline(
            StandardScaler(), SVC(C=1.0, kernel="rbf", random_state=42)
        ),
    }

    print("\n─── SVM & KNN Baselines (leak-free Pipelines) ───────────")
    for name, pipe in baselines.items():
        cv_base = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="balanced_accuracy", n_jobs=-1
        ).mean()
        pipe.fit(X_train, y_train)
        test_base = balanced_accuracy_score(y_test, pipe.predict(X_test))
        print(f"  {name:20s} cv_bal_acc={cv_base:.4f}  test_bal_acc={test_base:.4f}")

    # 7. Save artifacts relative to script directory & print report
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "feature_importances_comparison.csv"
    imp_df.to_csv(csv_path, index=False)

    print(f"\nSaved: {csv_path}")
    print("\nClassification report (RF-500 on X_test):")
    print(classification_report(y_test, rf_ref.predict(X_test)))


if __name__ == "__main__":
    main()
