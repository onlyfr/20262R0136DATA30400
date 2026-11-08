#!/bin/bash
# Reproduces the whole pipeline: domain MLM -> bi-encoder -> cross-encoder -> test predictions.
# Result: outputs/submission.csv.  Checkpoints go to outputs/ and are re-used if they already exist.
# Needs the dataset in ./dataset and the packages of requirements.txt (pip install -r requirements.txt).
set -e
cd "$(dirname "$0")"
python main.py all
