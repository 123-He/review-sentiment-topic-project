import joblib
from dataclasses import asdict
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from .config import VectorizerConfig, TrainConfig

def build_pipeline(algo: str, vec: VectorizerConfig, train_cfg: TrainConfig) -> Pipeline:
    vectorizer = TfidfVectorizer(
        ngram_range=(vec.ngram_min, vec.ngram_max),
        min_df=vec.min_df,
        max_df=vec.max_df,
    )

    if algo == "lr":
        clf = LogisticRegression(max_iter=train_cfg.max_iter, class_weight=train_cfg.class_weight)
    elif algo == "svm":
        clf = LinearSVC(class_weight=train_cfg.class_weight)
    else:
        raise ValueError("algo must be one of: lr, svm")

    return Pipeline([("tfidf", vectorizer), ("clf", clf)])

def train_and_save(df, text_col="clean_text", label_col="label", algo="lr",
                   vec=None, train_cfg=None, model_out="models/model.joblib"):
    if vec is None:
        vec = VectorizerConfig()
    if train_cfg is None:
        train_cfg = TrainConfig()

    X = df[text_col].astype(str).values
    y = df[label_col].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=train_cfg.test_size, random_state=train_cfg.random_state, stratify=y
    )

    pipe = build_pipeline(algo, vec, train_cfg)
    pipe.fit(X_train, y_train)

    payload = {
        "pipeline": pipe,
        "algo": algo,
        "vectorizer_config": asdict(vec),
        "train_config": asdict(train_cfg),
        "label_convention": "1=BAD, 0=GOOD",
    }

    import os
    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    joblib.dump(payload, model_out)

    return payload, (X_train, X_test, y_train, y_test)

def load_model(model_path: str):
    return joblib.load(model_path)
