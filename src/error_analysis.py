import os
import numpy as np
import pandas as pd

def export_error_samples(df, model_payload, out_dir: str, text_col="clean_text", label_col="label", n: int = 50):
    os.makedirs(out_dir, exist_ok=True)
    pipe = model_payload["pipeline"]
    X = df[text_col].astype(str).values
    y_true = df[label_col].astype(int).values
    y_pred = pipe.predict(X)

    fn = df[(y_true == 1) & (y_pred == 0)][[text_col, label_col]].head(n).copy()
    fp = df[(y_true == 0) & (y_pred == 1)][[text_col, label_col]].head(n).copy()

    fn.to_csv(os.path.join(out_dir, "fn_samples.csv"), index=False)
    fp.to_csv(os.path.join(out_dir, "fp_samples.csv"), index=False)
