from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)


def build_dataset(seed: int = 42, n: int = 100) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    income = np.concatenate([rng.exponential(40000, n - 3), [5e5, 7.5e5, 1.2e6]])
    df = pd.DataFrame({
        "age": rng.integers(20, 65, n).astype(float),
        "income": income,
        "score": np.round(rng.uniform(40, 100, n), 1),
        "segment": rng.choice(["retail", "smb", "mid"], size=n),
    })
    y = 0.4 * df["score"].to_numpy() + 0.15 * df["age"].to_numpy() + rng.normal(0, 3, n)
    return df, y


def summarize_scalers(X_tr: pd.DataFrame, X_te: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    numeric_cols = ["age", "income", "score"]
    scalers = {
        "std": StandardScaler(),
        "mm": MinMaxScaler(),
        "rob": RobustScaler(),
    }
    summary: dict[str, dict[str, np.ndarray]] = {}
    for name, scaler in scalers.items():
        tr_scaled = scaler.fit_transform(X_tr[numeric_cols])
        te_scaled = scaler.transform(X_te[numeric_cols])
        summary[name] = {
            "tr_mean": np.round(tr_scaled.mean(axis=0), 2),
            "te_mean": np.round(te_scaled.mean(axis=0), 2),
        }
    return summary


def build_pipeline(alpha: float = 1.0) -> Pipeline:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, ["age", "income", "score"]),
        ("cat", categorical_pipe, ["segment"]),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("reg", Ridge(alpha=alpha)),
    ])


def main() -> None:
    df, y = build_dataset(seed=42, n=100)
    X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.2, random_state=42)

    print("Scaler summaries:", summarize_scalers(X_tr, X_te))

    pipeline = build_pipeline(alpha=1.0)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X_tr, y_tr, cv=cv, scoring="r2")

    pipeline.fit(X_tr, y_tr)
    test_r2 = pipeline.score(X_te, y_te)
    print(f"train size={len(X_tr)}, test size={len(X_te)}, cv_r2={scores.mean():.4f}, test_r2={test_r2:.4f}")


if __name__ == "__main__":
    main()
