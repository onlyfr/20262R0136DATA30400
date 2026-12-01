"""Baseline 2: dense retrieval with a pretrained BERT, no training.  Run from anywhere:  python baseline/dense_retrieval.py

bert-base-uncased as it is: query = the five reviews written one after another (512 tokens), item = title + store + features +
description (256 tokens), mean-pooled last layer, cosine similarity, top-10.  No MLM adaptation, no fine-tuning, no BM25.
Prints Recall@k on the validation queries and writes baseline/outputs/dense_retrieval/<STUDENT_ID>_final.csv for Kaggle."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from transformers import AutoModel, AutoTokenizer

from main import seed_everything
from src.common import load_data, log, recall, write_submission
from src.dense import DenseRetriever

STUDENT_ID = "2022320176"
BACKBONE = "bert-base-uncased"


def evaluate(ckpt, d, name, out_dir, limit=None):
    """Validation recall of the bi-encoder in `ckpt` (the 50k item vectors are cached there) and the Kaggle file of the test queries."""
    dense = DenseRetriever(ckpt, d["docs"])
    val = d["val"][:limit]
    top = dense.search([d["tr_rev"][i] for i in val], 100)
    gold = d["tr_gold"][val]
    log(f"{name} val " + " | ".join(f"R@{k} {100 * recall(top, gold, k):.2f}" for k in (1, 10, 50, 100)))
    top = dense.search(d["te_rev"][:limit], 10)
    write_submission(Path(out_dir) / f"{STUDENT_ID}_final.csv", d["te_qid"][:limit], d["item_ids"], top)


def run(limit=None, out_dir=HERE / "outputs" / "dense_retrieval"):
    """limit: use only the first `limit` validation / test queries (a quick check of the code path)."""
    seed_everything()
    d = load_data()
    ckpt = Path(out_dir) / "ckpt"
    if not (ckpt / "model.safetensors").exists():            # the pretrained weights, saved once so that DenseRetriever can cache the item vectors
        AutoTokenizer.from_pretrained(BACKBONE).save_pretrained(ckpt)
        AutoModel.from_pretrained(BACKBONE).save_pretrained(ckpt)
    evaluate(ckpt, d, f"dense retrieval ({BACKBONE}, no training)", out_dir, limit)


if __name__ == "__main__":
    run()
