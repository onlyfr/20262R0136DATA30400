"""Baseline 1: BM25 (basic setting)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from main import seed_everything
from src.bm25 import BM25, PRESETS, query_text
from src.common import load_data, log, recall, write_submission


def run(limit=None, out_dir=HERE.parent / "outputs_baseline" / "bm25"):
    seed_everything()
    d = load_data()
    bm25 = BM25(d["docs"], **PRESETS["basic"])
    val = d["val"][:limit]
    top = bm25.search([query_text(d["tr_rev"][i]) for i in val], 100)
    gold = d["tr_gold"][val]
    line = "BM25 val " + " | ".join(f"R@{k} {100 * recall(top, gold, k):.2f}" for k in (1, 10, 50, 100))
    log(line)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "val.txt").write_text(line + "\n")
    top = bm25.search([query_text(r) for r in d["te_rev"][:limit]], 10)
    write_submission(Path(out_dir) / "submission.csv", d["te_qid"][:limit], d["item_ids"], top)


if __name__ == "__main__":
    run()
