import joblib
import numpy as np
import pandas as pd
import pytest

from ml_pipeline import add_domain_features, build_preprocessor, run_pipeline


def test_run_pipeline_exports_artifacts(tmp_path, monkeypatch):
    df = pd.DataFrame({
        "Survived": [0, 1] * 20,
        "Pclass": [1, 2, 3] * 13 + [1],
        "Name": ["Braund, Mr. Owen Harris", "Cumings, Mrs. John Bradley"] * 20,
        "Sex": ["male", "female"] * 20,
        "Age": [22.0, None] * 20,
        "SibSp": [1, 0] * 20,
        "Parch": [0, 1] * 20,
        "Ticket": ["A/5"] * 40,
        "Fare": [7.25, 71.28] * 20,
        "Cabin": [None] * 40,
        "Embarked": ["S", "C", "Q", "S"] * 10,
    })
    csv_file = tmp_path / "titanic.csv"
    df.to_csv(csv_file, index=False)
    out_dir = tmp_path / "artifacts"

    run_pipeline(csv_file, out_dir=out_dir)

    npz = np.load(out_dir / "titanic_preprocessed.npz", allow_pickle=True)
    assert npz["X_train"].shape[1] == npz["X_test"].shape[1]
    assert np.isfinite(npz["X_train"]).all()
    assert np.isfinite(npz["X_test"]).all()
    assert (out_dir / "titanic_preprocessor.joblib").is_file()
    assert (out_dir / "titanic_manifest.json").is_file()


def test_unseen_category_and_title_capping():
    df = pd.DataFrame({
        "Name": ["Doe, Mr. John", "Roe, Dr. Jane", "Smith, Baron von Weirdo."],
        "SibSp": [0, 1, 0],
        "Parch": [0, 0, 0],
        "Age": [30.0, 40.0, np.nan],
        "Fare": [10.0, 20.0, 30.0],
        "Sex": ["male", "female", "male"],
        "Embarked": ["S", "C", "Q"],
    })
    feat = add_domain_features(df)
    assert set(feat["title"]) == {"Mr", "Dr", "Rare"}

    prep = build_preprocessor(
        ["age", "fare", "family_size", "is_alone"],
        ["sex", "embarked", "title"],
    )
    train_x = feat.iloc[:2].drop(columns=["name", "sibsp", "parch"])
    test_x = (
        feat.iloc[2:]
        .drop(columns=["name", "sibsp", "parch"])
        .assign(embarked=["X"])
    )


    out_train = prep.fit_transform(train_x)
    out_test = prep.transform(test_x)
    assert out_train.shape[1] == out_test.shape[1]
    assert np.isfinite(out_test).all()


def test_rejects_non_finite_after_transform(monkeypatch, tmp_path):
    df = pd.DataFrame({
        "Survived": [0, 1] * 10,
        "Pclass": [1, 3] * 10,
        "Name": ["A, Mr. B", "C, Miss. D"] * 10,
        "Sex": ["male", "female"] * 10,
        "Age": [20.0, 30.0] * 10,
        "SibSp": [0] * 20,
        "Parch": [0] * 20,
        "Fare": [10.0] * 20,
        "Embarked": ["S"] * 20,
    })
    csv_file = tmp_path / "titanic.csv"
    df.to_csv(csv_file, index=False)

    monkeypatch.setattr(
        "ml_pipeline.ColumnTransformer.transform",
        lambda self, X: np.full((len(X), 5), np.nan),
    )
    with pytest.raises(ValueError, match="Non-finite"):
        run_pipeline(csv_file, out_dir=tmp_path / "out")
