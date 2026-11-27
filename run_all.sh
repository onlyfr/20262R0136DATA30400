#!/bin/bash
# Reproduces the whole pipeline with roberta-large: domain MLM -> bi-encoder -> cross-encoder -> test predictions.
# Result: outputs_large/submission.csv.  Checkpoints go to outputs_large/ and are re-used if they already exist.
# Needs the dataset in ./dataset and the packages of requirements.txt (pip install -r requirements.txt).
set -e
cd "$(dirname "$0")"
W=outputs_large
python main.py mlm     --work $W --mlm_lr 2e-5
python main.py dense   --work $W --dense_lr 1e-5
python main.py ce      --work $W --ce_lr 1e-5 --select
python main.py predict --work $W --select
