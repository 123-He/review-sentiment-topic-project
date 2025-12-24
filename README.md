# Review Sentiment (Bad vs Good) + Negative Topic Mining (TF-IDF + LR/SVM)

A clean, GitHub-ready **student-friendly** project template for:
1) cleaning raw review text
2) training a **baseline** text classifier (**Logistic Regression** or **Linear SVM**) to detect **bad reviews**
3) evaluating with **PR-AUC/AP**, Precision/Recall/F1, confusion matrix
4) explaining predictions via **top weighted n-grams**
5) mining **negative topics** (LDA) from predicted/true bad reviews

> Default convention: **label=1 means BAD (negative review)**, label=0 means GOOD.

---

## Quick start

### 1) Create env + install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Put your dataset into `data/raw/`
Expected format (CSV):
- `review_text` (required)
- either `label` (0/1) **or** `rating` (1–5) to auto-generate labels

Example:
- If you have ratings: 1–2 => BAD, 4–5 => GOOD, 3 => dropped by default.

### 3) Run the end-to-end pipeline (recommended)
```bash
python -m src.cli run-all --input data/raw/reviews.csv --text-col review_text --rating-col rating --algo lr
```

Outputs:
- processed data: `data/processed/reviews_processed.csv`
- trained model: `models/model.joblib`
- evaluation: `reports/metrics.json` + curves/plots in `reports/figures/`
- explanations: `reports/top_features_bad.csv` + `reports/top_features_good.csv`
- error analysis: `reports/fn_samples.csv` + `reports/fp_samples.csv`
- negative topics: `reports/negative_topics.md`

---

## Commands (modular)

### Preprocess
```bash
python -m src.cli preprocess --input data/raw/reviews.csv --output data/processed/reviews_processed.csv --text-col review_text --rating-col rating
```

### Train
```bash
python -m src.cli train --input data/processed/reviews_processed.csv --algo lr --model-out models/model.joblib
# or:
python -m src.cli train --input data/processed/reviews_processed.csv --algo svm --model-out models/model.joblib
```

### Evaluate
```bash
python -m src.cli evaluate --input data/processed/reviews_processed.csv --model models/model.joblib --out-dir reports
```

### Explain (top weighted n-grams)
```bash
python -m src.cli explain --model models/model.joblib --out-dir reports --topk 25
```

### Error analysis (export FN/FP text)
```bash
python -m src.cli error-analysis --input data/processed/reviews_processed.csv --model models/model.joblib --out-dir reports --n 50
```

### Topic modeling on BAD reviews (LDA)
```bash
python -m src.cli topic --input data/processed/reviews_processed.csv --model models/model.joblib --out-dir reports --k 8
```

---

## Notes on labels

You can supply:
- `label` column: 1=BAD, 0=GOOD
OR
- `rating` column + thresholds:
  - default: 1–2 => BAD, 4–5 => GOOD, 3 => dropped
  - customize via CLI flags: `--bad-max 2 --good-min 4 --drop-neutral 1`

---

## Project structure

- `src/` core code (cleaning, modeling, evaluation, explain, topic)
- `data/raw/` your original CSV
- `data/processed/` cleaned + labeled CSV
- `models/` saved model (`joblib`)
- `reports/` metrics, plots, explanations, samples, topic report
- `examples/` a tiny demo dataset you can run immediately

---

## License
MIT (feel free to use for internship applications).
