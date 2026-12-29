from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ─── 1. Synthetic housing data ────────────────────────────────────
np.random.seed(42)
n = 200
size = np.random.normal(1500, 400, n)
bedrooms = np.random.randint(1, 6, n).astype(float)
age = np.random.normal(20, 10, n).clip(0, 60)

price = 150 * size + 20000 * bedrooms - 1000 * age + np.random.normal(0, 15000, n)

df = pd.DataFrame({
    "size_sqft": size,
    "bedrooms": bedrooms,
    "age_years": age,
    "price": price,
})

X = df[["size_sqft", "bedrooms", "age_years"]]
y = df["price"]

# Split before any preprocessing to prevent test leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ─── 2. Named pipelines + CV alpha selection ──────────────────────
alphas = np.logspace(-2, 4, 25)

models = {
    "LinearRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression(fit_intercept=True)),
    ]),
    "RidgeCV": Pipeline([
        ("scaler", StandardScaler()),
        ("model", RidgeCV(alphas=alphas, cv=5)),
    ]),
    "LassoCV": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LassoCV(alphas=alphas, cv=5, max_iter=10000, random_state=42)),
    ]),
}

rows = []
predictions = {}

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    predictions[name] = y_pred

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    estimator = pipe.named_steps["model"]
    best_alpha = getattr(estimator, "alpha_", None)

    rows.append({
        "Model": name,
        "Best Alpha": "-" if best_alpha is None else f"{best_alpha:.2f}",
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
    })

results_df = pd.DataFrame(rows)
print("\n─── Model Comparison ─────────────────────")
print(results_df.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

# ─── 3. Raw-scale OLS coefficients (interpretability) ─────────────
lr_raw = LinearRegression().fit(X_train, y_train)
print("\n─── Coefficients (raw scale) ─────────────")
for feat, coef in zip(X.columns, lr_raw.coef_):
    print(f"  {feat:15s}: {coef:+,.2f}")
print(f"  {'intercept':15s}: {lr_raw.intercept_:+.2f}")

# ─── 4. Diagnostic plots (aligned test indices) ───────────────────
output_dir = Path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)

y_test_aligned = y_test.reset_index(drop=True)
y_pred_lr = pd.Series(predictions["LinearRegression"]).reset_index(drop=True)
residuals = y_test_aligned - y_pred_lr

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

axes[0].scatter(y_test_aligned, y_pred_lr, alpha=0.75)
lims = [min(y_test_aligned.min(), y_pred_lr.min()), max(y_test_aligned.max(), y_pred_lr.max())]
axes[0].plot(lims, lims, "--", linewidth=1.5)
axes[0].set_title("Predicted vs Actual (LinearRegression)")
axes[0].set_xlabel("Actual Price")
axes[0].set_ylabel("Predicted Price")

axes[1].scatter(y_pred_lr, residuals, alpha=0.75)
axes[1].axhline(0, linestyle="--", linewidth=1.5)
axes[1].set_title("Residuals vs Predicted")
axes[1].set_xlabel("Predicted Price")
axes[1].set_ylabel("Residual (Actual - Predicted)")

plt.tight_layout()
plt.savefig(output_dir / "w3d1_diagnostics.png", dpi=150)
plt.close()

# ─── 5. PolynomialFeatures(degree=2) check ────────────────────────
poly_pipe = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("scaler", StandardScaler()),
    ("model", LinearRegression()),
])
poly_pipe.fit(X_train, y_train)
y_poly_pred = poly_pipe.predict(X_test)
print(
    f"\nPoly(deg=2) Test R²: {r2_score(y_test, y_poly_pred):.4f} | "
    f"RMSE: {np.sqrt(mean_squared_error(y_test, y_poly_pred)):,.2f}"
)
