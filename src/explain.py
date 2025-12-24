import os
import pandas as pd
import numpy as np

def export_top_features(model_payload, out_dir: str, topk: int = 25):
    os.makedirs(out_dir, exist_ok=True)
    pipe = model_payload["pipeline"]
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]

    if not hasattr(clf, "coef_"):
        raise ValueError("Classifier does not expose coef_ (not a linear model).")

    feature_names = vec.get_feature_names_out()
    weights = clf.coef_[0]

    bad_idx = np.argsort(weights)[-topk:][::-1]
    good_idx = np.argsort(weights)[:topk]

    pd.DataFrame({"feature": feature_names[bad_idx], "weight": weights[bad_idx]}).to_csv(
        os.path.join(out_dir, "top_features_bad.csv"), index=False
    )
    pd.DataFrame({"feature": feature_names[good_idx], "weight": weights[good_idx]}).to_csv(
        os.path.join(out_dir, "top_features_good.csv"), index=False
    )
