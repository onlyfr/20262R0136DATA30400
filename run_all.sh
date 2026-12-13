#!/bin/bash
# Test predictions with the released weights (outputs/ckpt_dense, outputs/ckpt_ce) -> outputs/submission.csv.
# Needs the dataset in ./dataset and the packages of requirements.txt.  Training from scratch: see README.
set -e
cd "$(dirname "$0")"
python main.py predict
