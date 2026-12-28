import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_ecommerce_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Create domain, datetime, and ratio features without target leakage."""
    df = raw_df.copy()

    # Ordinal encoding for ordered city tiers
    tier_map = {"Metro": 0, "Tier1": 1, "Tier2": 2, "Tier3": 3}
    df["city_code"] = df["city_tier"].map(tier_map)

    # Datetime features (pandas 4-safe day_of_week)
    order_dt = pd.to_datetime(df["order_time"])
    df["hour"] = order_dt.dt.hour
    df["day_of_week"] = order_dt.dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_night"] = ((df["hour"] < 6) | (df["hour"] >= 22)).astype(int)

    # Ratio interaction (guard against zero items)
    safe_items = df["items_ordered"].clip(lower=1)
    df["value_per_item"] = (df["order_value"] / safe_items).round(2)

    # Age buckets
    df["age_group"] = pd.cut(
        df["customer_age"],
        bins=[0, 25, 35, 50, 100],
        labels=["Young", "Prime", "Senior", "Elder"],
    )
    return df


def train_and_evaluate(df: pd.DataFrame) -> Pipeline:
    feature_cols = [
        "customer_age",
        "order_value",
        "items_ordered",
        "city_tier",
        "city_code",
        "hour",
        "day_of_week",
        "is_weekend",
        "is_night",
        "value_per_item",
        "age_group",
    ]
    X = df[feature_cols]
    y = df["returned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    # Guard k_neighbors against small minority counts in the training split
    minority_count = int(y_train.value_counts().min())
    if minority_count < 2:
        raise ValueError("Need at least 2 minority samples in X_train to apply SMOTE.")
    k_neighbors = min(3, minority_count - 1)

    numeric_cols = [
        "customer_age",
        "order_value",
        "items_ordered",
        "city_code",
        "hour",
        "day_of_week",
        "is_weekend",
        "is_night",
        "value_per_item",
    ]
    categorical_cols = ["city_tier", "age_group"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    # SMOTE runs strictly inside the imblearn pipeline on X_train; X_test stays untouched
    clf = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("smote", SMOTE(random_state=42, k_neighbors=k_neighbors)),
            ("model", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )

    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1]

    print(f"Minority count in train: {minority_count} | SMOTE k_neighbors: {k_neighbors}")
    print(classification_report(y_test, preds, digits=3, zero_division=0))
    print(f"ROC-AUC: {roc_auc_score(y_test, probs):.3f}")
    return clf


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 200
    raw = pd.DataFrame(
        {
            "customer_age": rng.integers(18, 70, n),
            "order_value": rng.exponential(scale=150, size=n).round(2),
            "items_ordered": rng.integers(1, 15, n),
            "city_tier": rng.choice(["Metro", "Tier1", "Tier2", "Tier3"], n),
            "order_time": pd.date_range("2024-01-01", periods=n, freq="3h"),
            "returned": rng.choice([0, 1], n, p=[0.85, 0.15]),
        }
    )

    engineered = build_ecommerce_features(raw)

    # Lightweight unit checks
    assert engineered["city_code"].isna().sum() == 0, "Unmapped city_tier found"
    assert np.isfinite(engineered["value_per_item"]).all(), "Non-finite ratio"
    assert set(engineered["returned"].unique()).issubset({0, 1})

    print("Return rate by weekend:")
    print(engineered.groupby("is_weekend", observed=False)["returned"].mean().round(3))
    print("\nReturn rate by age group:")
    print(engineered.groupby("age_group", observed=False)["returned"].mean().round(3))

    train_and_evaluate(engineered)
