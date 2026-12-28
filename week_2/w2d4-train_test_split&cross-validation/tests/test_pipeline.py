import numpy as np
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import RobustScaler

from train_test_cross_validation import build_dataset, build_pipeline


def test_reproducible_cv_scores() -> None:
    df, y = build_dataset(seed=42, n=100)
    X_tr, _, y_tr, _ = train_test_split(df, y, test_size=0.2, random_state=42)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scores_a = cross_val_score(build_pipeline(), X_tr, y_tr, cv=cv, scoring="r2")
    scores_b = cross_val_score(build_pipeline(), X_tr, y_tr, cv=cv, scoring="r2")
    assert np.allclose(scores_a, scores_b)


def test_no_test_fit_leakage_and_unseen_category() -> None:
    df, y = build_dataset(seed=42, n=100)
    X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.2, random_state=42)

    pipeline = build_pipeline()
    pipeline.fit(X_tr, y_tr)

    # Verify scaler parameters come from X_tr only, not a fit on X_te
    expected_te_income = RobustScaler().fit(X_tr[["income"]]).transform(X_te[["income"]])
    actual_te_income = pipeline.named_steps["prep"].transform(X_te)[:, 1:2]
    assert np.allclose(actual_te_income, expected_te_income)

    # Verify unseen categories do not crash prediction
    X_te_unseen = X_te.copy()
    X_te_unseen.loc[X_te_unseen.index[0], "segment"] = "enterprise_new"
    preds = pipeline.predict(X_te_unseen)
    assert preds.shape == (len(X_te_unseen),)
    assert np.isfinite(preds).all()
    assert np.isfinite(pipeline.score(X_te, y_te))
