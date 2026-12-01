"""DATA304 final project: which product are these reviews about?

    python main.py <stage>

Each commit adds one stage to STAGES.
"""
import argparse
import random
from pathlib import Path

import numpy as np

from src.bm25 import BM25, PRESETS, query_text
from src.common import SEED, WORK_DIR, load_data, log, recall, save_runs, topk_indices, write_submission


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
    bm25 = BM25(d["docs"], **PRESETS[args.bm25])
    val = d["val"]
    top = bm25.search([query_text(d["tr_rev"][i]) for i in val], 100)
    gold = d["tr_gold"][val]
    log("BM25 val " + " | ".join(f"R@{k} {100 * recall(top, gold, k):.2f}" for k in (1, 10, 50, 100)))


def stage_mlm(args):
    """Domain-adaptive MLM -> <models>/ckpt_mlm."""
    from src.dense import train_mlm      # imported here so the CPU-only stages above do not need torch
    train_mlm(load_data(), models_dir(args) / "ckpt_mlm", epochs=args.mlm_epochs, lr=args.mlm_lr, batch=args.mlm_batch,
              grad_ckpt=not args.no_grad_ckpt)


def models_dir(args):
    """Folder holding ckpt_mlm / ckpt_dense / ckpt_ce: --models, else --work.  Results (val_runs.npz, test scores,
    submission.csv) always go to --work, so one set of trained models can be evaluated under several settings."""
    return Path(args.models or args.work)


def mlm_checkpoint(args):
    """Starting point of the bi-encoder / cross-encoder: --init, else <models>/ckpt_mlm.  Stops early with a clear message."""
    path = Path(args.init) if args.init else models_dir(args) / "ckpt_mlm"
    if not (path / "config.json").exists():
        raise SystemExit(f"MLM checkpoint not found: {path}\n"
                         f"Run `python main.py mlm --work {models_dir(args)}` first, or point to an existing one with --init <dir> "
                         f"(e.g. --init outputs/ckpt_mlm).")
    return str(path)


def stage_dense(args):
    """Bi-encoder training (from the MLM checkpoint) -> <models>/ckpt_dense, then dense-only retrieval on val."""
    from src.dense import DenseRetriever, train_dense
    d = load_data()
    ckpt = models_dir(args) / "ckpt_dense"
    init = mlm_checkpoint(args) if not (ckpt / "model.safetensors").exists() else ""      # only needed for training
    train_dense(d, init, ckpt, epochs=args.dense_epochs, lr=args.dense_lr, batch=args.dense_batch, temp=args.temp,
                grad_ckpt=not args.no_grad_ckpt)
    # Training and inference pack the 5 reviews with water-fill (see concat_reviews).  DenseRetriever reads the choice from the checkpoint
    # (a checkpoint without this file is read with equal shares), so every later stage and `predict` use it without a flag.
    (ckpt / "dense_config.json").write_text('{"waterfill": true}')
    val = d["val"]
    top = DenseRetriever(ckpt, d["docs"]).search([d["tr_rev"][i] for i in val], 100)
    gold = d["tr_gold"][val]
    save_runs(args.work, val_qid=np.array(d["tr_qid"])[val], val_gold=gold, dense_top=top)
    log("dense val " + " | ".join(f"R@{k} {100 * recall(top, gold, k):.2f}" for k in (1, 10, 50, 100)))


def stage_hybrid(args):
    """First stage on val: BM25 only, dense only and dense+BM25 mixes (z-scored); candidate recall at several depths."""
    from src.dense import DenseRetriever, HybridRetriever
    d = load_data()
    hybrid = HybridRetriever(DenseRetriever(models_dir(args) / "ckpt_dense", d["docs"]), BM25(d["docs"], **PRESETS[args.bm25]), w=args.w)
    val = d["val"]
    rev_lists, gold = [d["tr_rev"][i] for i in val], d["tr_gold"][val]
    weights = sorted({0.0, 0.5, 0.7, args.w, 1.0})
    tops = {w: [] for w in weights}
    for s in range(0, len(rev_lists), 500):                    # score matrices once per chunk, every mix reuses them
        dense_s, bm25_s = hybrid.parts(rev_lists[s: s + 500])
        for w in weights:
            tops[w].append(topk_indices(hybrid.mix(dense_s, bm25_s, w), 100))
    save_runs(args.work, val_qid=np.array(d["tr_qid"])[val], val_gold=gold, hybrid_top=np.vstack(tops[args.w]))
    for w in weights:
        top = np.vstack(tops[w])
        name = "BM25 only" if w == 0 else "dense only" if w == 1 else f"w={w}" + (" (default)" if w == args.w else "")
        log(f"{name:14s} " + " | ".join(f"R@{k} {100 * recall(top, gold, k):.2f}" for k in (1, 10, 50, 100)))


def stage_ce(args):
    """Cross-encoder (trained from the MLM checkpoint on hard negatives of the bi-encoder) -> <models>/ckpt_ce, then the full
    first stage + rerank + fusion pipeline on val."""
    from src.dense import DenseRetriever, HybridRetriever
    from src.rerank import CEScorer, fuse, mine_negatives, reorder, train_ce
    d, work = load_data(), Path(args.work)
    dense = DenseRetriever(models_dir(args) / "ckpt_dense", d["docs"])
    ckpt = models_dir(args) / "ckpt_ce"
    if not (ckpt / "head.pt").exists():
        init = mlm_checkpoint(args)                      # check before the slow negative mining
        negs = mine_negatives(dense, d, args.ce_pool)
        train_ce(d, init, ckpt, negs, epochs=args.ce_epochs, lr=args.ce_lr, queries_per_step=args.ce_queries,
                 group=args.ce_group, grad_ckpt=not args.no_grad_ckpt, select=not args.no_select)
    val = d["val"]
    rev_lists, gold = [d["tr_rev"][i] for i in val], d["tr_gold"][val]
    cands, hybrid_scores = HybridRetriever(dense, BM25(d["docs"], **PRESETS[args.bm25]), w=args.w).search(rev_lists, args.K)
    ce_scores = CEScorer(ckpt, d["docs"]).score(cands, rev_lists)
    save_runs(work, val_qid=np.array(d["tr_qid"])[val], val_gold=gold, cands=cands, hybrid_scores=hybrid_scores, ce_scores=ce_scores)
    for name, top in (("hybrid (first stage)", cands),
                      ("CE only", reorder(cands, ce_scores)),
                      (f"fusion lam={args.lam}", reorder(cands, fuse(ce_scores, hybrid_scores, args.lam)))):
        log(f"{name:22s} " + " | ".join(f"R@{k} {100 * recall(top, gold, k):.2f}" for k in (1, 10)))
    log(f"candidate ceiling: R@{args.K} {100 * recall(cands, gold, args.K):.2f}  (no reranking can exceed it)")


def cached_ce_scores(work, ckpt, docs, cands, rev_lists):
    """Test-set cross-encoder scores (the slow part), cached in <work>/ce_scores_test.npz.
    The cache is valid for the same checkpoint files and test reviews.  A query whose candidate ids *and their order* are unchanged
    keeps its cached scores; only the other queries are scored again (a pair's score does not depend on the other candidates)."""
    import hashlib
    import json
    from src.dense import md5_file
    from src.rerank import CEScorer, ce_select
    select = ce_select(ckpt)
    key = hashlib.md5(json.dumps([md5_file(ckpt / "model.safetensors"), md5_file(ckpt / "head.pt"),
                                  hashlib.md5(json.dumps(rev_lists).encode()).hexdigest()] + (["select"] if select else [])).encode()).hexdigest()
    path = work / "ce_scores_test.npz"
    scores, todo = np.zeros(cands.shape, dtype=np.float32), np.arange(len(cands))
    if path.exists():
        z = np.load(path)
        if str(z["key"]) == key and z["cands"].shape == cands.shape:
            same = (z["cands"] == cands).all(1)
            scores[same], todo = z["scores"][same], np.flatnonzero(~same)
            log(f"cross-encoder scores from {path}: {same.sum()} queries reused, {len(todo)} to score")
    if len(todo):
        scores[todo] = CEScorer(ckpt, docs).score(cands[todo], [rev_lists[i] for i in todo])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, key=key, cands=cands, scores=scores)
    return scores


def stage_predict(args):
    """Test queries: hybrid top-K -> cross-encoder -> fusion -> top-10, written to <work>/submission.csv."""
    from src.dense import DenseRetriever, HybridRetriever
    from src.rerank import fuse, reorder
    d, work = load_data(), Path(args.work)
    rev_lists = d["te_rev"]
    hybrid = HybridRetriever(DenseRetriever(models_dir(args) / "ckpt_dense", d["docs"]), BM25(d["docs"], **PRESETS[args.bm25]), w=args.w)
    cands, hybrid_scores = hybrid.search(rev_lists, args.K)
    log(f"first stage done for {len(rev_lists)} test queries, scoring {cands.size} (query, item) pairs with the cross-encoder")
    ce_scores = cached_ce_scores(work, models_dir(args) / "ckpt_ce", d["docs"], cands, rev_lists)
    write_submission(work / "submission.csv", d["te_qid"], d["item_ids"], reorder(cands, fuse(ce_scores, hybrid_scores, args.lam)))


def stage_all(args):
    """The whole pipeline from scratch (every training stage is skipped when its checkpoint already exists)."""
    for stage in ("mlm", "dense", "ce", "predict"):
        log(f"===== {stage} =====")
        seed_everything()          # same random state as running this stage on its own
        STAGES[stage](args)


STAGES = {"data": stage_data, "bm25": stage_bm25, "mlm": stage_mlm, "dense": stage_dense, "hybrid": stage_hybrid, "ce": stage_ce,
          "predict": stage_predict, "all": stage_all}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--work", default=str(WORK_DIR), help="results are written here (and checkpoints, unless --models is given)")
    p.add_argument("--models", default="", help="folder with ckpt_mlm / ckpt_dense / ckpt_ce to read (and train into); default: --work")
    p.add_argument("--no_grad_ckpt", action="store_true", help="faster but needs more GPU memory")
    p.add_argument("--mlm_epochs", type=int, default=2)
    p.add_argument("--mlm_lr", type=float, default=2e-5)
    p.add_argument("--mlm_batch", type=int, default=32)
    p.add_argument("--init", default="", help="dense and ce: checkpoint to start from (default <models>/ckpt_mlm)")
    p.add_argument("--dense_epochs", type=int, default=2)
    p.add_argument("--dense_lr", type=float, default=1e-5)
    p.add_argument("--dense_batch", type=int, default=32)
    p.add_argument("--temp", type=float, default=0.05, help="InfoNCE temperature")
    p.add_argument("--bm25", choices=sorted(PRESETS), default="tuned", help="BM25 setting: basic (plain formula) or tuned (stop words removed, 1 + log tf query weights, k1=2)")
    p.add_argument("--w", type=float, default=0.85, help="hybrid: weight of the dense score (BM25 gets 1 - w)")
    p.add_argument("--ce_epochs", type=int, default=2)
    p.add_argument("--ce_lr", type=float, default=1e-5)
    p.add_argument("--ce_queries", type=int, default=8, help="CE: queries per training step")
    p.add_argument("--ce_group", type=int, default=4, help="CE: items per query in the listwise loss (1 gold + group-1 negatives)")
    p.add_argument("--ce_pool", type=int, default=30, help="CE: negatives are drawn from the bi-encoder's top-<pool> (gold removed)")
    p.add_argument("--no_select", action="store_true", help="CE training only (ablation): keep the first tokens of every review instead of choosing "
                   "the review sentences per candidate item.  Inference follows the setting stored with the checkpoint (ce_config.json)")
    p.add_argument("--K", type=int, default=35, help="candidates passed to the cross-encoder")
    p.add_argument("--lam", type=float, default=0.7, help="fusion: weight of the cross-encoder score (first stage gets 1 - lam)")
    args = p.parse_args()
    seed_everything()
    STAGES[args.stage](args)


if __name__ == "__main__":
    main()
