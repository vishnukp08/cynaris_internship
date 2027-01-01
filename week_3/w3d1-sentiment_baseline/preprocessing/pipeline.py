import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

_vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")


def preprocess(df: pd.DataFrame, fit: bool = True):
    # Pick target column (adjust name if your dataset uses a different label column)
    target_candidates = ["sentiment", "label", "target", "score"]
    target_col = next((c for c in target_candidates if c in df.columns), df.columns[-1])

    # Pick text column
    text_candidates = ["text", "review", "comment", "tweet", "sentence", "content"]
    text_col = next((c for c in text_candidates if c in df.columns), None)

    y = df[target_col]

    if text_col is not None:
        texts = df[text_col].fillna("").astype(str)
        X = _vectorizer.fit_transform(texts) if fit else _vectorizer.transform(texts)
    else:
        X = df.drop(columns=[target_col]).select_dtypes(include="number").fillna(0)

    return X, y
