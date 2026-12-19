import numpy as np
import pandas as pd

EPSILON = 1e-8


def standardize_columns_safe(matrix: np.ndarray, eps: float = EPSILON) -> np.ndarray:
    """Column-wise z-score normalisation with a variance/epsilon guard."""
    arr = np.asarray(matrix, dtype=np.float64)
    col_mean = arr.mean(axis=0)
    col_std = arr.std(axis=0)
    col_range = arr.max(axis=0) - arr.min(axis=0)

    safe_mask = (col_std >= eps) & (col_range > 0.0)
    safe_std = np.where(safe_mask, col_std, 1.0)
    normalized = np.where(safe_mask, (arr - col_mean) / safe_std, 0.0)

    if not np.isfinite(normalized).all():
        raise ValueError("Non-finite values detected after z-score normalisation.")
    return normalized


def run_numpy_exercises(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)

    # EXERCISE 1: Create and explore arrays
    data = np.array([23, 45, 12, 67, 34, 89, 56, 78, 90, 11])
    print("=== Array Stats ===")
    print(f"Shape:   {data.shape}")
    print(f"Mean:    {data.mean():.2f}")
    print(f"Std:     {data.std():.2f}")
    print(f"Min/Max: {data.min()} / {data.max()}")

    # EXERCISE 2: Boolean masking — values above average
    threshold = data.mean()
    above_avg = data[data > threshold]
    print(f"\nAbove average ({threshold:.1f}): {above_avg}")

    # EXERCISE 3: Matrix operations
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])
    print("\n=== Matrix Operations ===")
    print("A + B =\n", A + B)
    print("A @ B (dot product) =\n", A @ B)
    print("Transpose A =\n", A.T)

    # EXERCISE 4: Broadcasting — safe z-score normalisation per column
    X = rng.integers(10, 100, size=(5, 3))
    print("\nOriginal data:\n", X)
    X_norm = standardize_columns_safe(X)
    print("Normalised (z-score):\n", X_norm.round(3))
    return X_norm


def run_pandas_cleaning() -> pd.DataFrame:
    raw = {
        "order_id": [101, 102, 102, 103, 104, 105, 106, 107],
        "city": [" kochi ", "bengaluru ", "bengaluru ", "Delhi", None, "Mumbai", "Kochi", "  "],
        "amount_inr": ["1500", "2300", "2300", np.nan, "4100", "invalid", "95000", "1800"],
        "rating": [1, 2, 2, 3, np.nan, 3, 1, 2],
        "order_date": [
            "2026-12-01",
            "2026-12-02",
            "2026-12-02",
            "2026-12-03",
            "bad_date",
            "2026-12-05",
            "2026-12-06",
            "2026-12-07",
        ],
        "empty_col": [np.nan] * 8,
    }
    df = pd.DataFrame(raw)
    initial_rows, initial_cols = df.shape

    print("\n=== INITIAL INSPECTION ===")
    print("Shape:", df.shape)
    null_pct = (df.isna().mean() * 100).round(1)
    print("Missing % per col:\n", null_pct)

    # 1. Drop columns that are 100% null (log before dropping)
    all_null_cols = [c for c in df.columns if df[c].isna().all()]
    if all_null_cols:
        print(f"Dropping all-null columns: {all_null_cols}")
        df = df.drop(columns=all_null_cols)

    # 2. Parse dates first so sort-before-dedup is deterministic
    df["order_date_parsed"] = pd.to_datetime(df["order_date"], errors="coerce")
    invalid_dates = int(df["order_date_parsed"].isna().sum())
    print(f"Invalid dates coerced to NaT: {invalid_dates}")

    # 3. Sort deterministically, remove exact duplicates, then deduplicate order_id
    df = df.sort_values(
        by=["order_id", "order_date_parsed"],
        ascending=[True, True],
        na_position="last",
    )
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["order_id"], keep="first")

    # 4. Standardise text & map labels safely
    df["city"] = (
        df["city"]
        .apply(lambda v: v.strip().title() if isinstance(v, str) else "Unknown")
        .replace({"": "Unknown"})
    )
    rating_map = {1: "bad", 2: "okay", 3: "good"}
    df["rating_label"] = df["rating"].map(rating_map).fillna("unrated")

    # 5. Numeric coercion, median imputation in float64, outlier clipping & downcast guard
    amount_num = pd.to_numeric(df["amount_inr"], errors="coerce").astype(np.float64)
    median_amount = amount_num.median()
    amount_filled = amount_num.fillna(median_amount)

    low, high = amount_filled.quantile([0.05, 0.95])
    amount_clipped = amount_filled.clip(lower=low, upper=high)

    if not np.isfinite(amount_clipped.to_numpy()).all():
        raise ValueError("Non-finite values detected in amount_inr after clipping.")

    df["amount_inr"] = amount_filled
    df["amount_inr_clipped_f32"] = amount_clipped.astype(np.float32)

    if not np.isfinite(df["amount_inr_clipped_f32"].to_numpy()).all():
        raise ValueError("Non-finite values detected after float32 downcast.")

    # 6. Forward-fill rating for single-step gaps, then drop rows missing valid order_date
    df["rating"] = df["rating"].ffill(limit=1)
    df = df.dropna(subset=["order_date_parsed"]).reset_index(drop=True)

    engineered_cols = ["order_date_parsed", "rating_label", "amount_inr_clipped_f32"]
    expected_cols = initial_cols - len(all_null_cols) + len(engineered_cols)

    assert df.shape[0] > 0, "Cleaned DataFrame is empty."
    assert df.shape[1] == expected_cols, (
        f"Unexpected column count: got {df.shape[1]}, expected {expected_cols}."
    )

    print(f"Rows retained: {len(df)}/{initial_rows}")
    print("\n=== CLEANED DATAFRAME ===")
    print(
        df[
            [
                "order_id",
                "city",
                "amount_inr",
                "amount_inr_clipped_f32",
                "rating",
                "rating_label",
                "order_date_parsed",
            ]
        ]
    )
    return df


if __name__ == "__main__":
    run_numpy_exercises()
    run_pandas_cleaning()
