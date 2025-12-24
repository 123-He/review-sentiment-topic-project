import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

def lda_topics_on_bad_reviews(df, model_payload, out_dir: str, text_col="clean_text",
                             k: int = 8, min_df: int = 5, max_df: float = 0.9, topn: int = 10):
    os.makedirs(out_dir, exist_ok=True)
    pipe = model_payload["pipeline"]
    X_text = df[text_col].astype(str).values
    y_pred = pipe.predict(X_text)

    bad_df = df[y_pred == 1].copy()
    if len(bad_df) < 30 and "label" in df.columns:
        bad_df = df[df["label"] == 1].copy()

    texts = bad_df[text_col].astype(str).tolist()
    if len(texts) < 10:
        raise ValueError("Too few BAD reviews to run topic modeling.")

    vec = CountVectorizer(stop_words="english", min_df=min_df, max_df=max_df)
    X = vec.fit_transform(texts)

    lda = LatentDirichletAllocation(n_components=k, random_state=42)
    doc_topic = lda.fit_transform(X)

    vocab = np.array(vec.get_feature_names_out())

    def top_words(t):
        w = lda.components_[t]
        ids = w.argsort()[-topn:][::-1]
        return vocab[ids].tolist()

    topic_id = doc_topic.argmax(axis=1)
    counts = pd.Series(topic_id).value_counts().sort_index()
    share = (counts / counts.sum()).round(4)

    lines = []
    lines.append("# Negative Topics (LDA)\n\n")
    lines.append(f"BAD reviews used: {len(texts)}\n\n")
    lines.append(f"Topics: {k}\n\n")

    for t in range(k):
        lines.append(f"## Topic {t} (share={share.get(t,0):.4f})\n")
        lines.append("**Top words:** " + ", ".join(top_words(t)) + "\n\n")
        idx = np.argsort(doc_topic[:, t])[-3:][::-1]
        lines.append("**Representative reviews:**\n")
        for i in idx:
            lines.append(f"- {texts[i][:240].replace('\n',' ')}\n")
        lines.append("\n")

    out_path = os.path.join(out_dir, "negative_topics.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(lines))

    bad_df = bad_df.reset_index(drop=True)
    bad_df["topic_id"] = topic_id
    bad_df.to_csv(os.path.join(out_dir, "bad_reviews_with_topics.csv"), index=False)
    return out_path
