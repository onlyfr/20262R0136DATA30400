"""DATA304 final project: which product are these reviews about?

    python main.py <stage>

Each commit adds one stage to STAGES.
"""
import argparse
import random
from pathlib import Path

import numpy as np

from src.bm25 import BM25, query_text
from src.common import SEED, WORK_DIR, load_data, log, recall


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def stage_data(args):
    """Sanity check of the data pipeline."""
    d = load_data()
    log(f"catalog {len(d['docs'])} | train {len(d['tr_rev'])} (fit {len(d['fit'])}, val {len(d['val'])}) | test {len(d['te_rev'])}")
    log("example review:", d["tr_rev"][0][0][:200])
    log("example item  :", d["docs"][d["tr_gold"][0]][:200])


def stage_bm25(args):
    """BM25 alone on the validation queries (full 50k pool)."""
    d = load_data()
    bm25 = BM25(d["docs"])
    val = d["val"]
    top = bm25.search([query_text(d["tr_rev"][i]) for i in val], 100)
    gold = d["tr_gold"][val]
    log("BM25 val " + " | ".join(f"R@{k} {100 * recall(top, gold, k):.2f}" for k in (1, 10, 50, 100)))


def stage_mlm(args):
    """Domain-adaptive MLM -> <work>/ckpt_mlm."""
    from src.dense import train_mlm      # imported here so the CPU-only stages above do not need torch
    train_mlm(load_data(), Path(args.work) / "ckpt_mlm", epochs=args.mlm_epochs, lr=args.mlm_lr, batch=args.mlm_batch,
              grad_ckpt=not args.no_grad_ckpt)


def stage_dense(args):
    """Bi-encoder training (from the MLM checkpoint) -> <work>/ckpt_dense, then dense-only retrieval on val."""
    from src.dense import DenseRetriever, train_dense
    d, work = load_data(), Path(args.work)
    ckpt = work / "ckpt_dense"
    train_dense(d, str(args.init or work / "ckpt_mlm"), ckpt, epochs=args.dense_epochs, lr=args.dense_lr, batch=args.dense_batch,
                temp=args.temp, grad_ckpt=not args.no_grad_ckpt)
    val = d["val"]
    top = DenseRetriever(ckpt, d["docs"]).search([d["tr_rev"][i] for i in val], 100)
    gold = d["tr_gold"][val]
    log("dense val " + " | ".join(f"R@{k} {100 * recall(top, gold, k):.2f}" for k in (1, 10, 50, 100)))


STAGES = {"data": stage_data, "bm25": stage_bm25, "mlm": stage_mlm, "dense": stage_dense}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--work", default=str(WORK_DIR), help="checkpoints are written here")
    p.add_argument("--no_grad_ckpt", action="store_true", help="faster but needs more GPU memory")
    p.add_argument("--mlm_epochs", type=int, default=2)
    p.add_argument("--mlm_lr", type=float, default=5e-5)
    p.add_argument("--mlm_batch", type=int, default=32)
    p.add_argument("--init", default="", help="dense: checkpoint to start from (default <work>/ckpt_mlm)")
    p.add_argument("--dense_epochs", type=int, default=2)
    p.add_argument("--dense_lr", type=float, default=2e-5)
    p.add_argument("--dense_batch", type=int, default=32)
    p.add_argument("--temp", type=float, default=0.05, help="InfoNCE temperature")
    args = p.parse_args()
    seed_everything()
    STAGES[args.stage](args)


if __name__ == "__main__":
    main()
