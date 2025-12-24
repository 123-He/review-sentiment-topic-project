import os, json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve
)

def _get_scores(model_payload, X):
    pipe = model_payload["pipeline"]
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)

def evaluate(model_payload, X, y_true, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    pipe = model_payload["pipeline"]
    y_pred = pipe.predict(X)
    y_score = _get_scores(model_payload, X)

    metrics = {
        "precision_bad": float(precision_score(y_true, y_pred, pos_label=1)),
        "recall_bad": float(recall_score(y_true, y_pred, pos_label=1)),
        "f1_bad": float(f1_score(y_true, y_pred, pos_label=1)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc_ap": float(average_precision_score(y_true, y_score)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
    }

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.figure(figsize=(6.5, 5.2))
    plt.plot(fpr, tpr, label=f"ROC (AUC={metrics['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random (AUC=0.5)")
    plt.xlabel("FPR (好评被误报为差评的比例)")
    plt.ylabel("TPR / Recall (差评召回率)")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "roc_curve.png"), dpi=160)
    plt.close()

    precision, recall, _ = precision_recall_curve(y_true, y_score, pos_label=1)
    plt.figure(figsize=(6.5, 5.2))
    plt.plot(recall, precision, label=f"PR (AP={metrics['pr_auc_ap']:.3f})")
    base = float(np.mean(y_true))
    plt.hlines(base, 0, 1, linestyles="--", label=f"Random baseline={base:.3f}")
    plt.xlabel("Recall (差评召回率)")
    plt.ylabel("Precision (差评精度)")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "pr_curve.png"), dpi=160)
    plt.close()

    import pandas as pd
    pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "y_score": y_score}).to_csv(
        os.path.join(out_dir, "predictions.csv"), index=False
    )
    return metrics
