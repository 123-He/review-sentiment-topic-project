import pandas as pd
from .text_cleaning import clean_english_text, looks_empty
from .config import LabelRule

def make_labels_from_rating(df: pd.DataFrame, rating_col: str, rule: LabelRule) -> pd.DataFrame:
    """Create label column where 1=BAD, 0=GOOD from rating (1-5)."""
    out = df.copy()
    r = pd.to_numeric(out[rating_col], errors="coerce")

    bad = r <= rule.bad_max
    good = r >= rule.good_min

    out.loc[bad, "label"] = 1
    out.loc[good, "label"] = 0

    if rule.drop_neutral:
        out = out[bad | good].copy()

    out["label"] = out["label"].astype(int)
    return out

def basic_preprocess(
    input_csv: str,
    output_csv: str,
    text_col: str,
    label_col: str | None = None,
    rating_col: str | None = None,
    rule: LabelRule | None = None,
    drop_short_tokens_lt: int = 3,
) -> pd.DataFrame:
    """Load CSV, clean text, drop empty/duplicates/too-short, and ensure label exists."""
    if rule is None:
        rule = LabelRule()

    df = pd.read_csv(input_csv)

    if text_col not in df.columns:
        raise ValueError(f"Missing text column: {text_col}")

    df = df[~df[text_col].apply(looks_empty)].copy()
    df["clean_text"] = df[text_col].astype(str).apply(clean_english_text)
    df = df.drop_duplicates(subset=["clean_text"]).copy()

    df["token_len"] = df["clean_text"].apply(lambda s: 0 if not s else len(s.split()))
    df = df[df["token_len"] >= drop_short_tokens_lt].copy()

    if label_col and label_col in df.columns:
        df["label"] = df[label_col].astype(int)
    elif rating_col and rating_col in df.columns:
        df = make_labels_from_rating(df, rating_col, rule)
    else:
        raise ValueError("Need either label_col (0/1) or rating_col (1-5).")

    keep = [c for c in [text_col, "clean_text", "label"] if c in df.columns]
    extra_cols = [c for c in df.columns if c not in keep and c not in {"token_len"}]
    df_out = df[keep + extra_cols].copy()

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df_out.to_csv(output_csv, index=False)
    return df_out
