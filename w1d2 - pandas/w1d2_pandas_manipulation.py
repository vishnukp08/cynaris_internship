import os
import pandas as pd

# Reference: Basic column drop, to_datetime, and row-filtering patterns adapted
# from DigitalSreeni (https://github.com/bnsreenu/python_for_microscopists)


def main() -> None:
    sales_file = "indian_sales.csv"
    meta_file = "city_meta.csv"
    summary_metrics: dict[str, int] = {}

    # --- SETUP: Create sample Indian datasets if they don't exist ---
    if not os.path.exists(sales_file):
        sample_sales = pd.DataFrame({
            "order_id": range(101, 113),
            "order_date": [
                "2026-12-01", "2026-12-02", "2026-12-02", "2026-12-03",
                "2026-12-03", "2026-12-04", "2026-12-05", "2026-12-05",
                "2026-12-06", "2026-12-07", "2026-12-08", "2026-12-09",
            ],
            "city": [
                "Bengaluru", "Mumbai", "Kochi", "Delhi", "Bengaluru", "Kochi",
                "Mumbai", "Chennai", "Delhi", "Bengaluru", "Kochi", "Chennai",
            ],
            "category": [
                "Electronics", "Clothing", "Electronics", "Groceries", "Groceries",
                "Clothing", "Electronics", "Groceries", "Clothing", "Clothing",
                "Groceries", "Electronics",
            ],
            "amount_inr": [15000, 2200, 12500, 850, 1200, 1800, 28000, 650, 3100, 2400, 950, 19000],
            "quantity": [1, 2, 1, 5, 3, 2, 2, 4, 3, 2, 4, 1],
            "legacy_flag": ["old"] * 12,  # Redundant column to demonstrate dropping
        })
        sample_sales.to_csv(sales_file, index=False)

    if not os.path.exists(meta_file):
        city_meta = pd.DataFrame({
            "city": ["Bengaluru", "Mumbai", "Kochi", "Delhi", "Chennai"],
            "state": ["Karnataka", "Maharashtra", "Kerala", "Delhi", "Tamil Nadu"],
            "tier": [1, 1, 2, 1, 1],
        })
        city_meta.to_csv(meta_file, index=False)

    # --- TASK 1: Load CSV and inspect shape, dtypes, info(), head(10) ---
    df = pd.read_csv(sales_file)
    print("Shape:", df.shape)
    print("\nInitial Data Types:\n", df.dtypes)
    print("\nDataFrame Info:")
    df.info()
    print("\nFirst 10 Rows:\n", df.head(10))

    # --- VIDEO PATTERN 1: Drop redundant column(s) with explicit assignment ---
    df = df.drop(["legacy_flag"], axis=1, errors="ignore")
    print("\nColumns after dropping 'legacy_flag':", list(df.columns))

    # --- VIDEO PATTERN 2: Convert order_date with explicit format + NaT audit ---
    initial_count = len(df)
    df["order_date"] = pd.to_datetime(df["order_date"], format="%Y-%m-%d", errors="coerce")
    df = df.dropna(subset=["order_date"])
    summary_metrics["order_date_na_dropped"] = initial_count - len(df)
    print("\nUpdated Data Types (after to_datetime):\n", df.dtypes)

    # --- TASK 2: Filter, Groupby, Merge (with key & NaN guards), Pivot Table ---
    # Filter: Exclude Delhi orders and keep orders above ₹1,000
    filtered_df = df[(df["city"] != "Delhi") & (df["amount_inr"] > 1000)]
    print("\nFiltered Orders (Excl. Delhi, Amount > ₹1,000):\n", filtered_df.head(5))

    # Groupby: Count, total, and average revenue per category
    category_summary = (
        df.groupby("category")["amount_inr"]
        .agg(["count", "sum", "mean"])
        .round(2)
    )
    print("\nRevenue by Category:\n", category_summary)

    # Merge: Validate join key uniqueness in city_meta.csv before left merge
    meta_df = pd.read_csv(meta_file)
    dup_cities = meta_df[meta_df.duplicated(subset=["city"], keep=False)]
    if not dup_cities.empty:
        raise ValueError(
            f"Duplicate city keys in {meta_file}: {dup_cities['city'].unique().tolist()}"
        )

    merged_df = pd.merge(df, meta_df, on="city", how="left")
    unmatched_count = int(merged_df["state"].isna().sum())
    summary_metrics["unmatched_after_merge"] = unmatched_count
    if unmatched_count > 0:
        print(f"\nWARNING: {unmatched_count} unmatched row(s) found after merge!")
    else:
        print("\nMerge check passed: 0 unmatched rows.")

    print("\nMerged DataFrame (with State & Tier):\n", merged_df.head(5))

    # Pivot Table: Total revenue by State (rows) vs Category (columns)
    pivot_df = pd.pivot_table(
        merged_df,
        values="amount_inr",
        index="state",
        columns="category",
        aggfunc="sum",
        fill_value=0,
    )
    print("\nPivot Table (State vs Category Revenue):\n", pivot_df)

    # --- TASK 3: Export CSV & Parquet and compare file sizes ---
    out_csv = "cleaned_indian_sales.csv"
    out_parquet = "cleaned_indian_sales.parquet"

    merged_df.to_csv(out_csv, index=False)
    merged_df.to_parquet(out_parquet, index=False)

    csv_size = os.path.getsize(out_csv)
    parquet_size = os.path.getsize(out_parquet)
    summary_metrics["csv_bytes"] = csv_size
    summary_metrics["parquet_bytes"] = parquet_size

    print("\nFile Size Comparison (N=12 rows):")
    print(f"CSV:     {csv_size} bytes")
    print(f"Parquet: {parquet_size} bytes")
    if parquet_size > csv_size:
        print(
            "Note: Parquet is larger here due to schema/metadata overhead on a "
            "tiny 12-row dataset."
        )

    print("\nSummary Metrics:", summary_metrics)


if __name__ == "__main__":
    main()
