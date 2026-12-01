#!/bin/bash
# Reproduces the whole pipeline with roberta-large: domain MLM -> bi-encoder -> cross-encoder (sentence selection) -> test predictions.
# Result: outputs/submission.csv.  A stage is skipped when its checkpoint already exists in outputs/ (put the downloaded weights there to
# run only the predictions).
# Needs the dataset in ./dataset and the packages of requirements.txt (pip install -r requirements.txt).
set -e
cd "$(dirname "$0")"
python main.py all
