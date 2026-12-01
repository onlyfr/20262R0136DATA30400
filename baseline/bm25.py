"""Baseline 1: plain BM25 (lexical retrieval).  Run from anywhere:  python baseline/bm25.py

The textbook formula of src/bm25.py (the BASIC setting: k1 = 1.5, b = 0.75, no stop-word removal, raw query term counts, no
tuning), the five reviews of an instance written one after another as the query.  No training.
Prints Recall@k on the validation queries (the same 2,000 as every other experiment) and writes the Kaggle file
baseline/outputs/bm25/<STUDENT_ID>_final.csv for the test queries."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from main import seed_everything
from src.bm25 import BM25, PRESETS, query_text
from src.common import load_data, log, recall, write_submission

STUDENT_ID = "2022320176"


def run(limit=None, out_dir=HERE / "outputs" / "bm25"):
    """limit: use only the first `limit` validation / test queries (a quick check of the code path)."""
    seed_everything()
    d = load_data()
    bm25 = BM25(d["docs"], **PRESETS["basic"])
    val = d["val"][:limit]
    top = bm25.search([query_text(d["tr_rev"][i]) for i in val], 100)
    gold = d["tr_gold"][val]
    log("BM25 val " + " | ".join(f"R@{k} {100 * recall(top, gold, k):.2f}" for k in (1, 10, 50, 100)))
    top = bm25.search([query_text(r) for r in d["te_rev"][:limit]], 10)
    write_submission(Path(out_dir) / f"{STUDENT_ID}_final.csv", d["te_qid"][:limit], d["item_ids"], top)


if __name__ == "__main__":
    run()
