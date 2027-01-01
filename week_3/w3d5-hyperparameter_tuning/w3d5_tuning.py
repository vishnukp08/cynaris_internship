import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def load_and_split_wine(test_size: float = 0.2, random_state: int = 42):
    """Load Wine dataset and perform a stratified train/test split."""
    data = load_wine()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def evaluate_baselines(X_train, X_test, y_train, y_test, cv):
    """Evaluate baseline models using leakage-free Pipelines and shared StratifiedKFold."""
    pipelines = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000)),
        ]),
        "Decision Tree": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", DecisionTreeClassifier(max_depth=5, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]),
        "SVM (RBF, C=10)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10, gamma="scale", random_state=42)),
        ]),
        "SVM (RBF, C=100)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=100, gamma="scale", random_state=42)),
        ]),
        "SVM (Linear, C=1)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="linear", C=1.0, random_state=42)),
        ]),
        "KNN (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "Naive Bayes": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GaussianNB()),
        ]),
    }

    print(f"{'Algorithm':22s} {'Test Acc':>10} {'F1 (macro)':>12} {'CV-5 mean':>12} {'CV-5 std':>10}")
    print("-" * 70)
    results = []
    fitted_pipes = {}
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        results.append((name, acc, f1, cv_scores.mean(), cv_scores.std()))
        fitted_pipes[name] = pipe
        print(f"{name:22s} {acc:10.4f} {f1:12.4f} {cv_scores.mean():12.4f} {cv_scores.std():10.4f}")

    return results, fitted_pipes


def tune_svm_and_knn(X_train, y_train, cv):
    """Run GridSearchCV for SVM and RandomizedSearchCV for KNN."""
    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(random_state=42)),
    ])
    svm_grid = {
        "clf__kernel": ["linear", "rbf"],
        "clf__C": [0.1, 1, 10, 100],
        "clf__gamma": ["scale", "auto"],
    }
    grid_search = GridSearchCV(
        svm_pipe, param_grid=svm_grid, cv=cv, scoring="f1_macro", n_jobs=-1
    )
    grid_search.fit(X_train, y_train)

    knn_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier()),
    ])
    knn_dist = {
        "clf__n_neighbors": list(range(1, 22, 2)),
        "clf__weights": ["uniform", "distance"],
        "clf__metric": ["euclidean", "manhattan"],
        "clf__p": [1, 2],
    }
    random_search = RandomizedSearchCV(
        knn_pipe,
        param_distributions=knn_dist,
        n_iter=20,
        cv=cv,
        scoring="f1_macro",
        random_state=42,
        n_jobs=-1,
    )
    random_search.fit(X_train, y_train)

    return grid_search, random_search


def nested_svm_score(X, y, random_state: int = 42) -> tuple[float, float]:
    """Return (mean, std) of nested CV macro-F1 to debias hyperparameter selection."""
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(random_state=random_state)),
    ])
    param_grid = {
        "clf__kernel": ["linear", "rbf"],
        "clf__C": [0.1, 1, 10, 100],
        "clf__gamma": ["scale", "auto"],
    }
    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=inner_cv,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
    )
    scores = cross_val_score(grid, X, y, cv=outer_cv, scoring="f1_macro")
    return float(scores.mean()), float(scores.std())


def evaluate_calibrated_svm(X_train, X_test, y_train, y_test, best_params):
    """Fit a calibrated SVM pipeline when class probabilities are needed."""
    calibrated_svm = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", CalibratedClassifierCV(
            SVC(
                kernel=best_params["clf__kernel"],
                C=best_params["clf__C"],
                gamma=best_params["clf__gamma"],
                random_state=42,
            ),
            cv=3,
            ensemble=False,
        )),
    ])
    calibrated_svm.fit(X_train, y_train)
    probs = calibrated_svm.predict_proba(X_test)
    preds = calibrated_svm.predict(X_test)
    return accuracy_score(y_test, preds), probs


def print_error_analysis(name, estimator, X_test, y_test):
    """Print confusion matrix and misclassified sample count for error review."""
    preds = estimator.predict(X_test)
    cm = confusion_matrix(y_test, preds)
    misclassified = int(np.sum(preds != y_test))
    print(f"\n--- Error Analysis: {name} ({misclassified}/{len(y_test)} errors) ---")
    print(cm)


def main():
    X_train, X_test, y_train, y_test = load_and_split_wine()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print(f"Train/Test split: {len(X_train)} / {len(X_test)} samples")

    results, fitted_pipes = evaluate_baselines(X_train, X_test, y_train, y_test, cv)
    best_base = max(results, key=lambda r: r[3])
    print(f"\nBest baseline by CV macro-F1: {best_base[0]} ({best_base[3]:.4f})")

    grid_search, random_search = tune_svm_and_knn(X_train, y_train, cv)

    print("\n--- GridSearchCV (SVM) ---")
    print("Best params:", grid_search.best_params_)
    print(f"Search CV F1 (optimistic): {grid_search.best_score_:.4f}")
    refit_cv = cross_val_score(
        grid_search.best_estimator_, X_train, y_train, cv=cv, scoring="f1_macro"
    )
    print(f"Refit CV F1 (same folds):  {refit_cv.mean():.4f} +/- {refit_cv.std():.4f}")
    nested_mean, nested_std = nested_svm_score(X_train, y_train)
    print(f"Nested CV F1 (debiased):   {nested_mean:.4f} +/- {nested_std:.4f}")

    grid_preds = grid_search.predict(X_test)
    print(f"Test Acc:                  {accuracy_score(y_test, grid_preds):.4f}")

    cal_acc, cal_probs = evaluate_calibrated_svm(
        X_train, X_test, y_train, y_test, grid_search.best_params_
    )
    print(f"Calibrated SVM Test Acc:   {cal_acc:.4f} (max prob sample 0: {cal_probs[0].max():.3f})")

    print("\n--- RandomizedSearchCV (KNN) ---")
    print("Best params:", random_search.best_params_)
    print(f"Search CV F1 (optimistic): {random_search.best_score_:.4f}")
    rand_preds = random_search.predict(X_test)
    print(f"Test Acc:                  {accuracy_score(y_test, rand_preds):.4f}")

    print_error_analysis("Random Forest", fitted_pipes["Random Forest"], X_test, y_test)
    print_error_analysis("Tuned SVM (GridSearchCV)", grid_search.best_estimator_, X_test, y_test)
    print_error_analysis("Tuned KNN (RandomizedSearchCV)", random_search.best_estimator_, X_test, y_test)


if __name__ == "__main__":
    main()
