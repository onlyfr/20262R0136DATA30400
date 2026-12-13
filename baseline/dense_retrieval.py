"""Baseline 2: pretrained bert-base-uncased bi-encoder, no training."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from transformers import AutoModel, AutoTokenizer

from main import seed_everything
from src.common import load_data, log, recall, write_submission
from src.dense import DenseRetriever

BACKBONE = "bert-base-uncased"


def evaluate(ckpt, d, name, out_dir, limit=None):
    dense = DenseRetriever(ckpt, d["docs"])
    val = d["val"][:limit]
    top = dense.search([d["tr_rev"][i] for i in val], 100)
    gold = d["tr_gold"][val]
    line = f"{name} val " + " | ".join(f"R@{k} {100 * recall(top, gold, k):.2f}" for k in (1, 10, 50, 100))
    log(line)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "val.txt").write_text(line + "\n")
    top = dense.search(d["te_rev"][:limit], 10)
    write_submission(Path(out_dir) / "submission.csv", d["te_qid"][:limit], d["item_ids"], top)


def run(limit=None, out_dir=HERE.parent / "outputs_baseline" / "dense_retrieval"):
    seed_everything()
    d = load_data()
    ckpt = Path(out_dir) / "ckpt"
    if not (ckpt / "model.safetensors").exists():
        AutoTokenizer.from_pretrained(BACKBONE).save_pretrained(ckpt)
        AutoModel.from_pretrained(BACKBONE).save_pretrained(ckpt)
    evaluate(ckpt, d, f"dense retrieval ({BACKBONE}, no training)", out_dir, limit)


if __name__ == "__main__":
    run()
