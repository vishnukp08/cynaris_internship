from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

_VEC_PATH = Path(__file__).resolve().parent / 'tfidf_vectorizer.joblib'
_vectorizer = TfidfVectorizer()


def preprocess(df: pd.DataFrame, fit: bool = False):
    global _vectorizer

    text_col = next((c for c in ('text', 'review', 'content', 'sentence') if c in df.columns), None)
    if text_col is None:
        raise KeyError(f'No text column found. Available columns: {list(df.columns)}')

    target_col = next((c for c in ('label', 'sentiment', 'target', 'y') if c in df.columns), None)
    if target_col is None:
        raise KeyError(f'No target column found. Available columns: {list(df.columns)}')

    texts = df[text_col].fillna('').astype(str)
    y = df[target_col]

    if fit:
        X_sparse = _vectorizer.fit_transform(texts)
        joblib.dump(_vectorizer, _VEC_PATH)
    else:
        if not _VEC_PATH.exists():
            raise FileNotFoundError(
                f'Fitted vectorizer not found at {_VEC_PATH}. Run with fit=True first.'
            )
        _vectorizer = joblib.load(_VEC_PATH)
        X_sparse = _vectorizer.transform(texts)

    feature_names = _vectorizer.get_feature_names_out()
    X_df = pd.DataFrame(X_sparse.toarray(), columns=feature_names, index=df.index)
    return X_df, y
