from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

# 1. Playground dataset + nominal track column
np.random.seed(7)
n = 80
df = pd.DataFrame({
    "age": np.random.randint(19, 28, n),
    "study_hrs": np.random.uniform(1, 8, n).round(1),
    "assignments": np.random.randint(0, 10, n),
    "midterm": np.random.randint(30, 100, n),
    "track": np.random.choice(["CS", "ECE", "MECH"], n),
})
df["final_score"] = (
    df["study_hrs"] * 8 + df["midterm"] * 0.5 + np.random.randn(n) * 5
).clip(0, 100).round(1)

missing_idx = np.random.choice(n, 8, replace=False)
df.loc[missing_idx, "study_hrs"] = np.nan
df["grade"] = pd.cut(
    df["final_score"],
    bins=[0, 59, 74, 89, 100],
    labels=["F", "C", "B", "A"],
    include_lowest=True,
)

# 2. Split BEFORE fitting imputers, encoders, scalers, or selectors
X = df.drop(columns=["final_score"])
y = df["final_score"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Encodings (fit on X_train only)
le = LabelEncoder()
_ = le.fit_transform(X_train["grade"].astype(str))  # 1D label/target demo

grade_order = [["F", "C", "B", "A"]]
oe = OrdinalEncoder(categories=grade_order)
X_train_ord = pd.DataFrame(
    oe.fit_transform(X_train[["grade"]].copy()),
    columns=["grade_ord"],
).reset_index(drop=True)
X_test_ord = pd.DataFrame(
    oe.transform(X_test[["grade"]].copy()),
    columns=["grade_ord"],
).reset_index(drop=True)

ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
X_train_ohe_arr = ohe.fit_transform(X_train[["track"]].copy())
X_test_ohe_arr = ohe.transform(X_test[["track"]].copy())
ohe_cols = ohe.get_feature_names_out(["track"])

X_train_ohe = pd.DataFrame(X_train_ohe_arr, columns=ohe_cols).reset_index(drop=True)
X_test_ohe = pd.DataFrame(X_test_ohe_arr, columns=ohe_cols).reset_index(drop=True)

# 4. Numeric imputation (fit on X_train only)
num_cols = ["age", "study_hrs", "assignments", "midterm"]
imputer = SimpleImputer(strategy="median")
X_train_num = pd.DataFrame(
    imputer.fit_transform(X_train[num_cols].copy()),
    columns=num_cols,
).reset_index(drop=True)
X_test_num = pd.DataFrame(
    imputer.transform(X_test[num_cols].copy()),
    columns=num_cols,
).reset_index(drop=True)

# 5. Scaling comparison + before/after plots
scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
    "RobustScaler": RobustScaler(),
}

out_dir = Path(__file__).resolve().parent
fig, axes = plt.subplots(len(scalers), 2, figsize=(10, 8), sharex=False)
study_idx = num_cols.index("study_hrs")

scaled_train_map = {}
scaled_test_map = {}

for row, (name, scaler) in enumerate(scalers.items()):
    train_scaled = scaler.fit_transform(X_train_num)
    test_scaled = scaler.transform(X_test_num)

    scaled_train_map[name] = pd.DataFrame(train_scaled, columns=num_cols)
    scaled_test_map[name] = pd.DataFrame(test_scaled, columns=num_cols)

    axes[row, 0].hist(X_train_num["study_hrs"], bins=12, color="#64748b")
    axes[row, 0].set_title(f"Before ({name}) - study_hrs")

    axes[row, 1].hist(train_scaled[:, study_idx], bins=12, color="#2563eb")
    axes[row, 1].set_title(f"After {name} - study_hrs")

fig.tight_layout()
plot_path = out_dir / "scaling_before_after.png"
fig.savefig(plot_path, dpi=150)
plt.close(fig)

# 6. Assemble feature matrices with verified alignment
X_train_fe = pd.concat(
    [scaled_train_map["StandardScaler"], X_train_ord, X_train_ohe],
    axis=1,
)
X_test_fe = pd.concat(
    [scaled_test_map["StandardScaler"], X_test_ord, X_test_ohe],
    axis=1,
)

assert X_train_fe.index.is_unique and X_test_fe.index.is_unique
assert list(X_train_fe.columns) == list(X_test_fe.columns)
assert not X_train_fe.isna().any().any() and not X_test_fe.isna().any().any()

# 7. SelectKBest (top 5) WITHOUT target-leaking grade_ord
X_train_clean = X_train_fe.drop(columns=["grade_ord"])
k_clean = min(5, X_train_clean.shape[1])
y_train_reset = y_train.reset_index(drop=True)

selector_clean = SelectKBest(score_func=f_regression, k=k_clean)
selector_clean.fit(X_train_clean, y_train_reset)

clean_ranking = (
    pd.DataFrame({
        "feature": X_train_clean.columns,
        "f_score": selector_clean.scores_,
        "selected": selector_clean.get_support(),
    })
    .sort_values("f_score", ascending=False)
)
print("=== Top 5 Features (grade_ord dropped - leakage-safe) ===")
print(clean_ranking.to_string(index=False))

# 8. Ablation check showing why grade_ord previously dominated
selector_leak = SelectKBest(score_func=f_regression, k=min(5, X_train_fe.shape[1]))
selector_leak.fit(X_train_fe, y_train_reset)
leak_ranking = (
    pd.DataFrame({
        "feature": X_train_fe.columns,
        "f_score": selector_leak.scores_,
        "selected": selector_leak.get_support(),
    })
    .sort_values("f_score", ascending=False)
    .head(5)
)
print("\n=== Ablation: With grade_ord included (target leakage) ===")
print(leak_ranking.to_string(index=False))
print(f"\nSaved plot to: {plot_path}")
