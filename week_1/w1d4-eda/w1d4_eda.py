from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def build_student_playground() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "student_id": range(1, 21),
            "name": [f"Student_{i}" for i in range(1, 21)],
            "age": rng.integers(20, 26, 20),
            "math": rng.integers(50, 100, 20),
            "python": rng.integers(45, 100, 20),
            "ml_score": rng.integers(40, 100, 20).astype(float),
            "attended": rng.choice([True, False], 20, p=[0.8, 0.2]),
        }
    )
    df.loc[[3, 7, 14], "ml_score"] = np.nan

    cleaned = df.copy()
    cleaned["ml_score"] = cleaned["ml_score"].fillna(cleaned["ml_score"].median())
    cleaned["avg_score"] = cleaned[["math", "python", "ml_score"]].mean(axis=1).round(1)
    cleaned["grade"] = pd.cut(
        cleaned["avg_score"],
        bins=[-np.inf, 59, 74, 89, np.inf],
        labels=["F", "C", "B", "A"],
    )
    return cleaned


def exclude_id_columns(columns: list[str]) -> list[str]:
    return [
        col
        for col in columns
        if col.lower() != "id"
        and not col.lower().endswith("_id")
        and col.lower() != "passengerid"
    ]


def run_eda(df: pd.DataFrame, out_dir: Path, dataset_label: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Core inspections
    print(f"\n================ {dataset_label} ================")
    print(f"Shape: {df.shape}")
    print("\n--- df.info() ---")
    df.info()

    null_counts = df.isnull().sum()
    null_pct = (null_counts / max(len(df), 1) * 100).round(2)
    null_table = pd.DataFrame({"missing": null_counts, "pct": null_pct})
    print("\n--- Missing Values ---")
    print(null_table)

    numeric_all = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_features = exclude_id_columns(numeric_all)

    print("\n--- df.describe() (Numeric Features, IDs Excluded) ---")
    if numeric_features:
        print(df[numeric_features].describe().T)
    else:
        print("No numeric feature columns found.")

    # 2. Numeric distributions & correlation heatmap
    if numeric_features:
        n_cols = min(3, len(numeric_features))
        n_rows = int(np.ceil(len(numeric_features) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 3.8 * n_rows))
        axes_arr = np.atleast_1d(axes).ravel()

        for ax, col in zip(axes_arr, numeric_features):
            series = (
                pd.to_numeric(df[col], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            if series.empty:
                ax.set_visible(False)
                continue
            sns.histplot(series, kde=series.nunique() > 1, ax=ax)
            ax.set_title(f"{col} (n={len(series)})")

        for ax in axes_arr[len(numeric_features) :]:
            ax.set_visible(False)

        plt.tight_layout()
        plt.savefig(out_dir / "numeric_distributions.png", dpi=150)
        plt.close()

        corr_cols = [
            col
            for col in numeric_features
            if pd.to_numeric(df[col], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .nunique(dropna=True)
            > 1
        ]
        if len(corr_cols) >= 2:
            corr = (
                df[corr_cols]
                .replace([np.inf, -np.inf], np.nan)
                .corr(numeric_only=True)
            )
            plt.figure(
                figsize=(
                    max(6, len(corr_cols) * 0.95),
                    max(5, len(corr_cols) * 0.85),
                )
            )
            sns.heatmap(
                corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True
            )
            plt.title(f"Correlation Heatmap — {dataset_label}")
            plt.tight_layout()
            plt.savefig(out_dir / "correlation_heatmap.png", dpi=150)
            plt.close()

    # 3. Top-10 category counts
    cat_cols = [
        c
        for c in df.select_dtypes(
            include=["object", "category", "string", "bool"]
        ).columns
        if c.lower() != "name"
    ]
    for cat_col in cat_cols[:4]:
        top10 = (
            df[cat_col].astype("string").fillna("<MISSING>").value_counts().head(10)
        )
        if top10.empty:
            continue
        plt.figure(figsize=(8.5, 4.2))
        sns.barplot(x=top10.values, y=top10.index.astype(str))
        plt.title(f"Top-10 Categories: {cat_col}")
        plt.xlabel("Count")
        plt.ylabel(cat_col)
        plt.tight_layout()
        plt.savefig(out_dir / f"top10_{cat_col}.png", dpi=150)
        plt.close()

    # 4. Starter narrative + 5-observation report
    report_path = out_dir / "eda_report.md"
    top_missing = null_table.sort_values("missing", ascending=False).head(3).to_dict("index")
    report_lines = [
        f"# W1D4 EDA Report — {dataset_label}",
        "",
        "## 5 Observations (verify with exact console output)",
        f"1. Shape is `{df.shape[0]}` rows by `{df.shape[1]}` columns; ID columns were excluded from `corr()` to avoid artificial correlations.",
        f"2. Top missingness columns: `{top_missing}`.",
        "3. Check `describe()` for `mean` vs `50%` gaps to spot right-skewed columns before scaling.",
        "4. Inspect `correlation_heatmap.png` for pairs with `|r| > 0.7` (potential collinearity or leakage).",
        "5. Check `top10_*.png` for casing mismatches, trailing spaces, or `<MISSING>` buckets.",
        "",
        "## 200-Word Narrative Draft",
        (
            f"This EDA pass inspected `{dataset_label}` ({df.shape[0]} rows, {df.shape[1]} columns) using "
            "Pandas summaries, numeric histograms, correlation heatmaps, and top-10 category charts. "
            "Numeric features were filtered to exclude identifier columns so correlation estimates reflect "
            "genuine relationships rather than row ordering. Suspicious items to audit before modelling "
            "include missing-value concentrations, extreme tails where `max` diverges sharply from the "
            "median, and noisy text categories that can fragment one-hot encoding. Next fixes include "
            "fitting imputation strictly inside cross-validation folds, standardizing string casing and "
            "whitespace, applying log or quantile transforms to heavily skewed features, and dropping "
            "redundant or leakage-prone columns prior to training."
        ),
    ]
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Artifacts saved to: {out_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run W1D4 Exploratory Data Analysis.")
    parser.add_argument(
        "--csv", type=Path, default=None, help="Optional CSV path (e.g., data/train.csv)."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("w1d4-eda/outputs"),
        help="Output folder.",
    )
    args = parser.parse_args()

    student_df = build_student_playground()
    print("=== Student Playground Summary ===")
    print(student_df[["name", "avg_score", "grade", "attended"]].head())
    print(
        student_df.groupby("attended", observed=False)["avg_score"]
        .agg(["mean", "count"])
        .round(2)
    )
    run_eda(student_df, args.out_dir / "student_playground", "Student Playground")

    if args.csv is not None:
        real_df = pd.read_csv(args.csv)
        run_eda(real_df, args.out_dir / args.csv.stem, args.csv.stem)


if __name__ == "__main__":
    main()
