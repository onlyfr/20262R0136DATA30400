#!/bin/bash
# Read the dense, cross-encoder and metadata checkpoints from outputs/.
# Write the ten highest-ranked products per query to outputs/submission.csv.
set -e
cd "$(dirname "$0")"
python main.py predict
