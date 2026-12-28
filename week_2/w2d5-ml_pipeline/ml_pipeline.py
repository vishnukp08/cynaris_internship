import json
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

KNOWN_TITLES = {"Mr", "Mrs", "Miss", "Master", "Dr", "Rev", "Col", "Major", "Ms"}


def resolve_titanic_path(csv_path: str | Path) -> Path:
    candidate = Path(csv_path)
    if candidate.is_file():
        return candidate
    repo_root = Path(__file__).resolve().parents[2]
    for base in (Path(__file__).resolve().parent, repo_root):
        fallback = base / candidate
        if fallback.is_file():
            return fallback
    raise FileNotFoundError(f"Missing Titanic CSV: {csv_path}")


def load_titanic(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(resolve_titanic_path(csv_path))
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [c.strip().lower() for c in out.columns]
    if {"sibsp", "parch"}.issubset(out.columns):
        out["family_size"] = out["sibsp"].fillna(0) + out["parch"].fillna(0) + 1
        out["is_alone"] = (out["family_size"] == 1).astype(np.int64)
    if "name" in out.columns:
        raw_title = (
            out["name"]
            .astype(str)
            .str.extract(r",\s*([^\.]+)\.", expand=False)
            .str.strip()
            .fillna("Unknown")
        )
        out["title"] = raw_title.where(raw_title.isin(KNOWN_TITLES), "Rare")
    return out


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def run_pipeline(csv_path: str | Path, out_dir: str | Path = "artifacts/titanic_w2") -> None:
    df = add_domain_features(load_titanic(csv_path))
    target = "survived"
    drop_cols = [c for c in ["passengerid", "name", "ticket", "cabin", target] if c in df.columns]

    X = df.drop(columns=drop_cols)
    y = df[target].astype(np.int64)

    num_cols = [c for c in ["pclass", "age", "sibsp", "parch", "fare", "family_size", "is_alone"] if c in X.columns]
    cat_cols = [c for c in ["sex", "embarked", "title"] if c in X.columns]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(num_cols, cat_cols)
    X_train_p = preprocessor.fit_transform(X_train).astype(np.float32)
    X_test_p = preprocessor.transform(X_test).astype(np.float32)

    if not np.isfinite(X_train_p).all() or not np.isfinite(X_test_p).all():
        raise ValueError("Non-finite values detected after preprocessing")
    if X_train_p.shape[1] != X_test_p.shape[1]:
        raise ValueError("Train/test feature dimension mismatch")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path / "titanic_preprocessed.npz",
        X_train=X_train_p,
        X_test=X_test_p,
        y_train=y_train.to_numpy(),
        y_test=y_test.to_numpy(),
        feature_names=preprocessor.get_feature_names_out(),
    )
    joblib.dump(preprocessor, out_path / "titanic_preprocessor.joblib")

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "train_shape": list(X_train_p.shape),
        "test_shape": list(X_test_p.shape),
        "random_state": 42,
        "stratified": True,
    }
    (out_path / "titanic_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run_pipeline("data/titanic.csv")
