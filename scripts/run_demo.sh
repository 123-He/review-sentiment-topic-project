#!/usr/bin/env bash
set -e
python -m src.cli run-all --input examples/sample_reviews.csv --text-col review_text --rating-col rating --algo lr
echo "Open reports/metrics.json and reports/negative_topics.md"
