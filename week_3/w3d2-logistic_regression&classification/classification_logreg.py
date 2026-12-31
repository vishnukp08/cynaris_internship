import inspect
import warnings
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def fit_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    c_val: float,
) -> LogisticRegression:
    if c_val <= 0:
        raise ValueError("c_val must be > 0")

    params = inspect.signature(LogisticRegression.__init__).parameters
    kwargs: dict[str, object] = {"max_iter": 1000, "random_state": 42}
    if "alpha" in params:
        kwargs["alpha"] = 1.0 / c_val
    else:
        kwargs["C"] = c_val

    with warnings.catch_warnings():
        warnings.filterwarnings("default", category=UserWarning)
        clf = LogisticRegression(**kwargs)
        clf.fit(X_train, y_train)

    if np.any(clf.n_iter_ >= clf.max_iter):
        print(f"Warning: C={c_val} hit max_iter={clf.max_iter}")

    return clf


def main() -> None:
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target  # 0 = malignant, 1 = benign

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    c_values = [0.01, 1.0, 100.0]
    models: dict[float, LogisticRegression] = {}

    for c_val in c_values:
        clf = fit_logreg(X_train_s, y_train, c_val)
        models[c_val] = clf

        y_pred = clf.predict(X_test_s)
        y_prob = clf.predict_proba(X_test_s)[:, 1]

        print(f"=== C={c_val} ===")
        print(
            f"Accuracy: {accuracy_score(y_test, y_pred):.4f} | "
            f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}"
        )
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    clf_base = models[1.0]
    print("\nClassification Report (C=1.0):")
    print(
        classification_report(
            y_test,
            clf_base.predict(X_test_s),
            target_names=["Malignant", "Benign"],
        )
    )

    coef_df = pd.DataFrame({
        "feature": data.feature_names,
        "coef": clf_base.coef_[0],
    })
    coef_df["abs_coef"] = coef_df["coef"].abs()
    coef_df = (
        coef_df.sort_values("abs_coef", ascending=False)
        .drop(columns="abs_coef")
        .reset_index(drop=True)
    )
    print("Top 5 influential features (C=1.0):")
    print(coef_df.head().to_string(index=False))


if __name__ == "__main__":
    main()
