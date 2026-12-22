from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def simulate_training_curves(epochs: int = 20, seed: int = 42) -> pd.DataFrame:
    """Simulate reproducible training/validation loss and accuracy curves."""
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 2:
        raise ValueError("epochs must be an integer greater than or equal to 2.")

    rng = np.random.default_rng(seed)
    epoch_idx = np.arange(1, epochs + 1, dtype=np.int64)

    train_loss = np.clip(
        2.5 * np.exp(-0.15 * epoch_idx) + rng.normal(loc=0.0, scale=0.05, size=epochs),
        0.0,
        None,
    )
    val_loss = np.clip(
        2.8 * np.exp(-0.12 * epoch_idx) + rng.normal(loc=0.0, scale=0.10, size=epochs),
        0.0,
        None,
    )
    train_acc = np.clip(
        1.0 - 0.90 * np.exp(-0.20 * epoch_idx) + rng.normal(loc=0.0, scale=0.01, size=epochs),
        0.0,
        1.0,
    )
    val_acc = np.clip(
        1.0 - 0.95 * np.exp(-0.18 * epoch_idx) + rng.normal(loc=0.0, scale=0.015, size=epochs),
        0.0,
        1.0,
    )

    df = pd.DataFrame(
        {
            "epoch": epoch_idx,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
        }
    )
    df["acc_gap"] = df["train_acc"] - df["val_acc"]
    return df


def validate_curves_df(df: pd.DataFrame) -> None:
    """Ensure required columns exist, lengths match, and values are finite."""
    required = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "acc_gap"]
    if df.empty:
        raise ValueError("Training curves DataFrame is empty.")

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    lengths = {len(df[col]) for col in required}
    if len(lengths) != 1:
        raise ValueError("Mismatched column lengths in training curves DataFrame.")

    numeric_cols = ["train_loss", "val_loss", "train_acc", "val_acc", "acc_gap"]
    values = df[numeric_cols].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite (NaN or inf) values found in metric columns.")


def plot_training_dashboard(
    df: pd.DataFrame,
    save_path: Path,
    dpi: int = 150,
    show: bool = False,
) -> Path:
    """Render Matplotlib loss/accuracy panels + Seaborn gap chart and save cleanly."""
    validate_curves_df(df)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax_loss, ax_acc, ax_gap) = plt.subplots(1, 3, figsize=(16, 4.5))
    fig.suptitle("Model Training Dashboard (W1D5)", fontsize=13, fontweight="bold")

    try:
        # 1. Loss curves (Matplotlib OO API)
        ax_loss.plot(df["epoch"], df["train_loss"], "b-o", label="Train Loss", markersize=4)
        ax_loss.plot(df["epoch"], df["val_loss"], "r-s", label="Val Loss", markersize=4)
        ax_loss.set_title("Training & Validation Loss")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.legend()
        ax_loss.grid(alpha=0.3)

        # 2. Accuracy curves (Matplotlib OO API)
        ax_acc.plot(df["epoch"], df["train_acc"], "b-o", label="Train Acc", markersize=4)
        ax_acc.plot(df["epoch"], df["val_acc"], "r-s", label="Val Acc", markersize=4)
        ax_acc.set_title("Training & Validation Accuracy")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.set_ylim(0.0, 1.05)
        ax_acc.legend()
        ax_acc.grid(alpha=0.3)

        # 3. Generalization gap (Seaborn DataFrame API)
        sns.barplot(data=df, x="epoch", y="acc_gap", color="#4C72B0", ax=ax_gap)
        ax_gap.axhline(0.0, color="black", linewidth=0.9)
        ax_gap.set_title("Accuracy Gap (Train - Val)")
        ax_gap.set_xlabel("Epoch")
        ax_gap.set_ylabel("Gap")
        ax_gap.tick_params(axis="x", rotation=45, labelsize=8)

        # Order matters: tighten layout -> save -> close -> optional interactive show.
        fig.tight_layout()
        fig.savefig(save_path, dpi=dpi)

        if show:
            plt.show()
    finally:
        plt.close(fig)

    return save_path


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    output_file = base_dir / "outputs" / "training_curves.png"

    df = simulate_training_curves(epochs=20, seed=42)
    saved_path = plot_training_dashboard(df, save_path=output_file, dpi=150, show=False)

    if not saved_path.exists() or saved_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to generate non-empty chart at {saved_path}")

    print(f"Plot saved: {saved_path}")
    print(f"Final Train Acc: {df['train_acc'].iloc[-1]:.3f}")
    print(f"Final Val Acc:   {df['val_acc'].iloc[-1]:.3f}")


if __name__ == "__main__":
    main()