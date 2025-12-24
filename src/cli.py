import argparse, os
import pandas as pd

from .config import LabelRule, VectorizerConfig, TrainConfig
from .data_utils import basic_preprocess
from .modeling import train_and_save, load_model
from .evaluation import evaluate
from .explain import export_top_features
from .error_analysis import export_error_samples
from .topic import lda_topics_on_bad_reviews

def _ensure_dirs():
    for d in ["data/raw", "data/processed", "models", "reports"]:
        os.makedirs(d, exist_ok=True)

def cmd_preprocess(args):
    rule = LabelRule(bad_max=args.bad_max, good_min=args.good_min, drop_neutral=bool(args.drop_neutral))
    df = basic_preprocess(args.input, args.output, args.text_col, args.label_col, args.rating_col, rule, args.min_tokens)
    print(f"Saved processed data: {args.output} (rows={len(df)})")

def cmd_train(args):
    df = pd.read_csv(args.input)
    vec = VectorizerConfig(ngram_min=1, ngram_max=2, min_df=args.min_df, max_df=args.max_df)
    cfg = TrainConfig(test_size=args.test_size, random_state=args.seed, class_weight=args.class_weight, max_iter=args.max_iter)
    train_and_save(df, text_col=args.text_col, label_col="label", algo=args.algo, vec=vec, train_cfg=cfg, model_out=args.model_out)
    print(f"Saved model: {args.model_out}")

def cmd_evaluate(args):
    df = pd.read_csv(args.input)
    model = load_model(args.model)
    X = df[args.text_col].astype(str).values
    y = df["label"].astype(int).values
    metrics = evaluate(model, X, y, out_dir=args.out_dir)
    print(f"Saved metrics: {os.path.join(args.out_dir, 'metrics.json')}")
    print(f"PR-AUC(AP)={metrics['pr_auc_ap']:.4f} | ROC-AUC={metrics['roc_auc']:.4f}")

def cmd_explain(args):
    model = load_model(args.model)
    export_top_features(model, out_dir=args.out_dir, topk=args.topk)
    print("Saved top features.")

def cmd_error(args):
    df = pd.read_csv(args.input)
    model = load_model(args.model)
    export_error_samples(df, model, out_dir=args.out_dir, text_col=args.text_col, n=args.n)
    print("Saved FN/FP samples.")

def cmd_topic(args):
    df = pd.read_csv(args.input)
    model = load_model(args.model)
    path = lda_topics_on_bad_reviews(df, model, out_dir=args.out_dir, text_col=args.text_col, k=args.k, min_df=args.min_df, max_df=args.max_df, topn=args.topn)
    print(f"Saved topic report: {path}")

def cmd_run_all(args):
    processed = args.processed or "data/processed/reviews_processed.csv"
    rule = LabelRule(bad_max=args.bad_max, good_min=args.good_min, drop_neutral=bool(args.drop_neutral))
    basic_preprocess(args.input, processed, args.text_col, args.label_col, args.rating_col, rule, args.min_tokens)

    df = pd.read_csv(processed)
    vec = VectorizerConfig(ngram_min=1, ngram_max=2, min_df=args.min_df, max_df=args.max_df)
    cfg = TrainConfig(test_size=args.test_size, random_state=args.seed, class_weight=args.class_weight, max_iter=args.max_iter)
    payload, _ = train_and_save(df, text_col="clean_text", label_col="label", algo=args.algo, vec=vec, train_cfg=cfg, model_out=args.model_out)

    X = df["clean_text"].astype(str).values
    y = df["label"].astype(int).values
    metrics = evaluate(payload, X, y, out_dir=args.out_dir)

    export_top_features(payload, out_dir=args.out_dir, topk=args.topk)
    export_error_samples(df, payload, out_dir=args.out_dir, text_col="clean_text", n=args.n)
    lda_topics_on_bad_reviews(df, payload, out_dir=args.out_dir, text_col="clean_text", k=args.k, min_df=args.min_df, max_df=args.max_df, topn=args.topn)

    print("Done ✅")
    print(f"Processed: {processed}")
    print(f"Model: {args.model_out}")
    print(f"Reports: {args.out_dir}")
    print(f"PR-AUC(AP)={metrics['pr_auc_ap']:.4f} | ROC-AUC={metrics['roc_auc']:.4f}")

def build_parser():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("preprocess")
    sp.add_argument("--input", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--text-col", default="review_text")
    sp.add_argument("--label-col", default=None)
    sp.add_argument("--rating-col", default=None)
    sp.add_argument("--bad-max", type=int, default=2)
    sp.add_argument("--good-min", type=int, default=4)
    sp.add_argument("--drop-neutral", type=int, default=1)
    sp.add_argument("--min-tokens", type=int, default=3)
    sp.set_defaults(func=cmd_preprocess)

    sp = sub.add_parser("train")
    sp.add_argument("--input", required=True)
    sp.add_argument("--text-col", default="clean_text")
    sp.add_argument("--algo", choices=["lr", "svm"], default="lr")
    sp.add_argument("--model-out", default="models/model.joblib")
    sp.add_argument("--test-size", type=float, default=0.2)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--class-weight", default="balanced")
    sp.add_argument("--max-iter", type=int, default=400)
    sp.add_argument("--min-df", type=int, default=5)
    sp.add_argument("--max-df", type=float, default=0.9)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("evaluate")
    sp.add_argument("--input", required=True)
    sp.add_argument("--model", required=True)
    sp.add_argument("--text-col", default="clean_text")
    sp.add_argument("--out-dir", default="reports")
    sp.set_defaults(func=cmd_evaluate)

    sp = sub.add_parser("explain")
    sp.add_argument("--model", required=True)
    sp.add_argument("--out-dir", default="reports")
    sp.add_argument("--topk", type=int, default=25)
    sp.set_defaults(func=cmd_explain)

    sp = sub.add_parser("error-analysis")
    sp.add_argument("--input", required=True)
    sp.add_argument("--model", required=True)
    sp.add_argument("--text-col", default="clean_text")
    sp.add_argument("--out-dir", default="reports")
    sp.add_argument("--n", type=int, default=50)
    sp.set_defaults(func=cmd_error)

    sp = sub.add_parser("topic")
    sp.add_argument("--input", required=True)
    sp.add_argument("--model", required=True)
    sp.add_argument("--text-col", default="clean_text")
    sp.add_argument("--out-dir", default="reports")
    sp.add_argument("--k", type=int, default=8)
    sp.add_argument("--min-df", type=int, default=5)
    sp.add_argument("--max-df", type=float, default=0.9)
    sp.add_argument("--topn", type=int, default=10)
    sp.set_defaults(func=cmd_topic)

    sp = sub.add_parser("run-all")
    sp.add_argument("--input", required=True)
    sp.add_argument("--text-col", default="review_text")
    sp.add_argument("--label-col", default=None)
    sp.add_argument("--rating-col", default=None)
    sp.add_argument("--bad-max", type=int, default=2)
    sp.add_argument("--good-min", type=int, default=4)
    sp.add_argument("--drop-neutral", type=int, default=1)
    sp.add_argument("--min-tokens", type=int, default=3)
    sp.add_argument("--algo", choices=["lr", "svm"], default="lr")
    sp.add_argument("--processed", default=None)
    sp.add_argument("--model-out", default="models/model.joblib")
    sp.add_argument("--out-dir", default="reports")
    sp.add_argument("--test-size", type=float, default=0.2)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--class-weight", default="balanced")
    sp.add_argument("--max-iter", type=int, default=400)
    sp.add_argument("--min-df", type=int, default=5)
    sp.add_argument("--max-df", type=float, default=0.9)
    sp.add_argument("--topk", type=int, default=25)
    sp.add_argument("--n", type=int, default=50)
    sp.add_argument("--k", type=int, default=8)
    sp.add_argument("--topn", type=int, default=10)
    sp.set_defaults(func=cmd_run_all)

    return p

def main():
    _ensure_dirs()
    args = build_parser().parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
