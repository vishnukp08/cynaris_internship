from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)


def build_dataset(n_samples: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X_num, y = make_classification(
        n_samples=n_samples,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        random_state=seed,
    )

    df = pd.DataFrame(X_num, columns=[f"num_{i}" for i in range(6)])
    df["age"] = rng.integers(18, 60, size=n_samples).astype(float)
    df["income"] = np.round(rng.normal(50000, 15000, size=n_samples), 0)
    df["score"] = np.round(rng.uniform(0, 100, size=n_samples), 1)
    df["city"] = rng.choice(["Bengaluru", "Mumbai", "Delhi", "Pune"], size=n_samples)
    df["tier"] = rng.choice(["bronze", "silver", "gold", "platinum"], size=n_samples)
    df["target"] = y

    # Inject non-overlapping missingness and outliers
    df.loc[rng.choice(n_samples, size=int(0.10 * n_samples), replace=False), "age"] = np.nan
    df.loc[rng.choice(n_samples, size=int(0.15 * n_samples), replace=False), "income"] = np.nan
    df.loc[rng.choice(n_samples, size=int(0.05 * n_samples), replace=False), "city"] = np.nan
    df.loc[rng.choice(n_samples, size=int(0.03 * n_samples), replace=False), "num_0"] *= 12

    return df


def save_scaler_comparison(train_series: pd.Series, output_dir: Path) -> None:
    median_val = train_series.median()
    base = train_series.fillna(median_val).to_numpy().reshape(-1, 1)

    panels = {
        "Raw (imputed)": base,
        "StandardScaler": StandardScaler().fit_transform(base),
        "MinMaxScaler": MinMaxScaler().fit_transform(base),
        "RobustScaler": RobustScaler().fit_transform(base),
    }

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, (title, values) in zip(axes.ravel(), panels.items()):
        ax.hist(values.ravel(), bins=35, edgecolor="black", alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel("Value")
        ax.set_ylabel("Count")

    fig.tight_layout()
    fig.savefig(output_dir / "scaling_before_after.png", dpi=150)
    plt.close(fig)


def inspect_encoder_tradeoffs(df: pd.DataFrame) -> None:
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    ord_enc = OrdinalEncoder(
        categories=[["bronze", "silver", "gold", "platinum"]],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )
    ohe_city = ohe.fit_transform(df[["city"]].fillna("MISSING"))
    ord_tier = ord_enc.fit_transform(df[["tier"]])
    print(f"OneHot city shape: {ohe_city.shape} | Ordinal tier shape: {ord_tier.shape}")


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = build_dataset(n_samples=600, seed=42)
    inspect_encoder_tradeoffs(df)

    # Encode target outside feature matrix X
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(df["target"])
    X = df.drop(columns=["target"])

    # Split BEFORE any imputation, scaling, or selection
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Missingness indicators computed per split before imputation
    indicator_cols = ["age", "income", "city"]
    for col in indicator_cols:
        X_train = X_train.copy()
        X_test = X_test.copy()
        X_train[f"{col}_missing"] = X_train[col].isna().astype(int)
        X_test[f"{col}_missing"] = X_test[col].isna().astype(int)

    knn_num_cols = ["num_0", "num_1", "num_2", "num_3", "num_4", "num_5", "age", "income", "score"]
    indicator_feature_cols = [f"{col}_missing" for col in indicator_cols]
    nominal_cols = ["city"]
    ordinal_cols = ["tier"]

    num_pipeline = Pipeline(
        steps=[
            ("knn_imputer", KNNImputer(n_neighbors=5)),
            ("scaler", RobustScaler()),
        ]
    )

    nominal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    ordinal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[["bronze", "silver", "gold", "platinum"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, knn_num_cols),
            ("ind", SimpleImputer(strategy="constant", fill_value=0), indicator_feature_cols),
            ("nom", nominal_pipeline, nominal_cols),
            ("ord", ordinal_pipeline, ordinal_cols),
        ],
        remainder="drop",
    )

    # Save before/after scaling chart using training fold only
    save_scaler_comparison(X_train["num_0"], output_dir)

    # Fit preprocessing + selection strictly on train split
    X_train_proc = preprocessor.fit_transform(X_train, y_train)
    X_test_proc = preprocessor.transform(X_test)

    var_guard = VarianceThreshold(threshold=0.0)
    X_train_var = var_guard.fit_transform(X_train_proc)
    X_test_var = var_guard.transform(X_test_proc)

    feature_names = preprocessor.get_feature_names_out()[var_guard.get_support()]
    k = min(5, X_train_var.shape[1])

    selector = SelectKBest(score_func=f_classif, k=k)
    X_train_top = selector.fit_transform(X_train_var, y_train)
    X_test_top = selector.transform(X_test_var)

    top_mask = selector.get_support()
    top_df = pd.DataFrame(
        {
            "feature": feature_names[top_mask],
            "f_score": selector.scores_[top_mask],
            "p_value": selector.pvalues_[top_mask],
        }
    ).sort_values("f_score", ascending=False)

    print("\n=== Top 5 SelectKBest Features (Train Only) ===")
    print(top_df.to_string(index=False))

    # Baseline sanity check to confirm no target leakage
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_top, y_train)
    preds = clf.predict(X_test_top)
    probs = clf.predict_proba(X_test_top)[:, 1]

    print("\n=== Baseline Leakage / Sanity Check (Test Split) ===")
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    print(f"ROC-AUC:  {roc_auc_score(y_test, probs):.4f}")


if __name__ == "__main__":
    main()
