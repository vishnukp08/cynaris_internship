from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def main() -> None:
    housing = fetch_california_housing()
    X = pd.DataFrame(housing.data, columns=housing.feature_names)
    y = housing.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Fit scaler strictly on training data to avoid leakage
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge (alpha=1.0)": Ridge(alpha=1.0, random_state=42),
        "Lasso (alpha=0.01)": Lasso(alpha=0.01, max_iter=5000, random_state=42),
    }

    rows = []
    predictions = {}

    for name, model in models.items():
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)
        predictions[name] = y_pred

        mse = mean_squared_error(y_test, y_pred)
        rmse = float(np.sqrt(mse))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        rows.append({
            "Model": name,
            "MSE": round(mse, 4),
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "R2": round(r2, 4),
            "Zero_Coefs": int(np.sum(np.isclose(model.coef_, 0.0))),
        })

        if name == "LinearRegression":
            coef_df = pd.DataFrame({
                "feature": housing.feature_names,
                "coef_scaled": model.coef_,
            })
            coef_df["abs_coef"] = coef_df["coef_scaled"].abs()
            coef_df = (
                coef_df.sort_values("abs_coef", ascending=False)
                .drop(columns="abs_coef")
                .reset_index(drop=True)
            )
            print(f"Intercept: {model.intercept_:.4f}")
            print(coef_df.to_string(index=False), "\n")

    results_df = pd.DataFrame(rows)
    print(results_df.to_string(index=False))

    y_pred_lr = predictions["LinearRegression"]
    residuals = y_test - y_pred_lr

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].scatter(y_test, y_pred_lr, alpha=0.35, s=12)
    lims = [min(y_test.min(), y_pred_lr.min()), max(y_test.max(), y_pred_lr.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.5, label="y = x")
    axes[0].set_title("Predicted vs. Actual (LinearRegression)")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].legend()

    axes[1].scatter(y_pred_lr, residuals, alpha=0.35, s=12)
    axes[1].axhline(0, color="r", linestyle="--", linewidth=1.5)
    axes[1].set_title("Residuals vs. Predicted")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Residual (Actual - Predicted)")

    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "regression_diagnostics.png"

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
