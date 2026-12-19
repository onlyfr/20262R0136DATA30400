"""Rank catalog products for each review group.

Run python main.py all to train and predict, reusing existing checkpoints.
The mlm stage adapts the language model. The dense stage trains the bi-encoder.
The ce stage trains the cross-encoder and runs the metadata stage.
Use meta to train and calibrate metadata alone on hybrid retrieval scores.
Run python main.py predict to write submission.csv under --work (default outputs/)."""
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
    """Report dataset sizes and show an example review with its product."""
    d = load_data()
    log(f"catalog {len(d['docs'])} | train {len(d['tr_rev'])} (fit {len(d['fit'])}, val {len(d['val'])}) | test {len(d['te_rev'])}")
    log("example review:", d["tr_rev"][0][0][:200])
    log("example item  :", d["docs"][d["tr_gold"][0]][:200])


def stage_bm25(args):
    """Evaluate BM25 against the full catalog."""
    d = load_data()
    bm25 = BM25(d["docs"], **PRESETS[args.bm25])
    val = d["val"]
    top = bm25.search([query_text(d["tr_rev"][i]) for i in val], 100)
    gold = d["tr_gold"][val]
    log("BM25 val " + " | ".join(f"R@{k} {100 * recall(top, gold, k):.2f}" for k in (1, 10, 50, 100)))


def stage_mlm(args):
    """Adapt the language model to reviews and product text with masked language modeling (MLM)."""
    from src.dense import train_mlm
    train_mlm(load_data(), models_dir(args) / "ckpt_mlm", epochs=args.mlm_epochs, lr=args.mlm_lr, batch=args.mlm_batch,
              grad_ckpt=not args.no_grad_ckpt)


def models_dir(args):
    """Use --models for checkpoints when supplied, otherwise use --work."""
    return Path(args.models or args.work)


def mlm_checkpoint(args):
    """Use the supplied initial weights or the domain-adapted language model."""
    path = Path(args.init) if args.init else models_dir(args) / "ckpt_mlm"
    if not (path / "config.json").exists():
        raise SystemExit(f"MLM checkpoint not found: {path}\n"
                         f"Run `python main.py mlm --work {models_dir(args)}` first, or point to an existing one with --init <dir> "
                         f"(e.g. --init outputs/ckpt_mlm).")
    return str(path)


def stage_dense(args):
    """Train the bi-encoder and measure validation recall."""
    from src.dense import DenseRetriever, train_dense
    d = load_data()
    ckpt = models_dir(args) / "ckpt_dense"
    init = mlm_checkpoint(args) if not (ckpt / "model.safetensors").exists() else ""
    train_dense(d, init, ckpt, epochs=args.dense_epochs, lr=args.dense_lr, batch=args.dense_batch, temp=args.temp,
                grad_ckpt=not args.no_grad_ckpt)
    val = d["val"]
    top = DenseRetriever(ckpt, d["docs"]).search([d["tr_rev"][i] for i in val], 100)
    gold = d["tr_gold"][val]
    save_runs(args.work, val_qid=np.array(d["tr_qid"])[val], val_gold=gold, dense_top=top)
    log("dense val " + " | ".join(f"R@{k} {100 * recall(top, gold, k):.2f}" for k in (1, 10, 50, 100)))


def stage_hybrid(args):
    """Compare dense retrieval, BM25 and mixtures of their standardized scores."""
    from src.dense import DenseRetriever, HybridRetriever
    d = load_data()
    hybrid = HybridRetriever(DenseRetriever(models_dir(args) / "ckpt_dense", d["docs"]), BM25(d["docs"], **PRESETS[args.bm25]), w=args.w)
    val = d["val"]
    rev_lists, gold = [d["tr_rev"][i] for i in val], d["tr_gold"][val]
    weights = sorted({0.0, 0.5, 0.7, args.w, 1.0})
    tops = {w: [] for w in weights}
    # Reuse both score matrices for every mixture weight.
    for s in range(0, len(rev_lists), 500):
        dense_s, bm25_s = hybrid.parts(rev_lists[s: s + 500])
        for w in weights:
            tops[w].append(topk_indices(hybrid.mix(dense_s, bm25_s, w), 100))
    save_runs(args.work, val_qid=np.array(d["tr_qid"])[val], val_gold=gold, hybrid_top=np.vstack(tops[args.w]))
    for w in weights:
        top = np.vstack(tops[w])
        name = "BM25 only" if w == 0 else "dense only" if w == 1 else f"w={w}" + (" (configured)" if w == args.w else "")
        log(f"{name:14s} " + " | ".join(f"R@{k} {100 * recall(top, gold, k):.2f}" for k in (1, 10, 50, 100)))


def validation_pool(args, d, dense):
    """Retrieve one hybrid pool for calibration and optional CE evaluation."""
    from src.dense import HybridRetriever
    from src.metadata import POOL_SIZE
    reviews = [d["tr_rev"][i] for i in d["val"]]
    hybrid = HybridRetriever(dense, BM25(d["docs"], **PRESETS[args.bm25]), w=args.w)
    log(f"Retrieving hybrid top {POOL_SIZE} for {len(reviews)} validation queries")
    cands, scores = hybrid.search(reviews, POOL_SIZE)
    return reviews, cands, scores


def stage_meta(args):
    """Train the review set encoder and calibrate it without loading the cross-encoder."""
    from src.dense import DenseRetriever
    from src.metadata import train_metadata
    d = load_data()
    dense = DenseRetriever(models_dir(args) / "ckpt_dense", d["docs"])
    _, cands, scores = validation_pool(args, d, dense)
    train_metadata(d, models_dir(args) / "ckpt_meta", cands, scores)


def stage_ce(args):
    """Evaluate the cross-encoder before metadata selection, then calibrate on the full hybrid pool."""
    from src.dense import DenseRetriever
    from src.metadata import POOL_SIZE, train_metadata
    from src.rerank import CEScorer, fuse, mine_negatives, reorder, train_ce
    if not 0 < args.K <= POOL_SIZE:
        raise ValueError(f"K must be between 1 and {POOL_SIZE}")
    d, work = load_data(), Path(args.work)
    dense = DenseRetriever(models_dir(args) / "ckpt_dense", d["docs"])
    ckpt = models_dir(args) / "ckpt_ce"
    if not (ckpt / "head.pt").exists():
        init = mlm_checkpoint(args)
        negs = mine_negatives(dense, d, args.ce_pool)
        train_ce(d, init, ckpt, negs, epochs=args.ce_epochs, lr=args.ce_lr, queries_per_step=args.ce_queries,
                 group=args.ce_group, grad_ckpt=not args.no_grad_ckpt, select=not args.no_select)
    val = d["val"]
    gold = d["tr_gold"][val]
    rev_lists, pool, pool_scores = validation_pool(args, d, dense)
    cands, hybrid_scores = pool[:, :args.K], pool_scores[:, :args.K]
    ce_scores = CEScorer(ckpt, d["docs"]).score(cands, rev_lists)
    save_runs(work, val_qid=np.array(d["tr_qid"])[val], val_gold=gold, cands=cands, hybrid_scores=hybrid_scores, ce_scores=ce_scores)
    for name, top in (("hybrid (first stage)", cands),
                      ("CE only", reorder(cands, ce_scores)),
                      (f"fusion lam={args.lam}", reorder(cands, fuse(ce_scores, hybrid_scores, args.lam)))):
        log(f"{name:22s} " + " | ".join(f"R@{k} {100 * recall(top, gold, k):.2f}" for k in (1, 10)))
    log(f"Hybrid candidate recall before metadata selection: R@{args.K} {100 * recall(cands, gold, args.K):.2f}")
    train_metadata(d, models_dir(args) / "ckpt_meta", pool, pool_scores)


def cached_ce_scores(work, ckpt, docs, cands, rev_lists):
    """Match cached products within each query, assuming the same ordered catalog."""
    import hashlib
    import json
    from src.dense import md5_file
    from src.rerank import CEScorer, ce_select
    select = ce_select(ckpt)
    key = hashlib.md5(json.dumps([md5_file(ckpt / "model.safetensors"), md5_file(ckpt / "head.pt"),
                                  hashlib.md5(json.dumps(rev_lists).encode()).hexdigest()] + (["select"] if select else [])).encode()).hexdigest()
    path = work / "ce_scores_test.npz"
    scores = np.full(cands.shape, np.nan, dtype=np.float32)
    if path.exists():
        with np.load(path) as z:
            if str(z["key"]) == key:
                old, values = z["cands"], z["scores"]
                if old.shape == values.shape and len(old) == len(cands):
                    for start in range(0, len(cands), 512):
                        sl = slice(start, start + 512)
                        i, j, k = np.where(cands[sl, :, None] == old[sl, None, :])
                        scores[start + i, j] = values[start + i, k]
    missing = ~np.isfinite(scores)
    counts = missing.sum(axis=1)
    log(f"CE pairs: {scores.size - missing.sum()} reused, {missing.sum()} to score")
    if missing.any():
        scorer = CEScorer(ckpt, docs)
        # Group equal miss counts so that the scorer receives rectangular batches.
        for n in np.unique(counts[counts > 0]):
            rows = np.flatnonzero(counts == n)
            cols = np.nonzero(missing[rows])[1].reshape(len(rows), n)
            ix = (rows[:, None], cols)
            scores[ix] = scorer.score(cands[ix], [rev_lists[i] for i in rows],
                                      queries_per_batch=max(8, 200 // n))
        if not np.isfinite(scores).all():
            raise ValueError("Invalid CE scores")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, key=key, cands=cands, scores=scores)
    return scores


def stage_predict(args):
    """Retrieve 100 products, select a shortlist with metadata and rerank it with the cross-encoder."""
    from src.dense import DenseRetriever, HybridRetriever
    from src.metadata import POOL_SIZE, load_config, select_candidates
    for name in ("config.json", "encoder.pt"):
        path = models_dir(args) / "ckpt_meta" / name
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Restore ckpt_meta or run the meta stage first.")
    load_config(models_dir(args) / "ckpt_meta")
    d, work = load_data(), Path(args.work)
    rev_lists = d["te_rev"]
    hybrid = HybridRetriever(DenseRetriever(models_dir(args) / "ckpt_dense", d["docs"]), BM25(d["docs"], **PRESETS[args.bm25]), w=args.w)
    cands, hybrid_scores = hybrid.search(rev_lists, POOL_SIZE)
    cands, hybrid_scores, delta = select_candidates(
        d, models_dir(args) / "ckpt_meta", cands, hybrid_scores, args.K
    )
    log(f"Metadata selection complete for {len(rev_lists)} test queries ({cands.size} pairs before CE cache lookup)")
    ce_scores = cached_ce_scores(work, models_dir(args) / "ckpt_ce", d["docs"], cands, rev_lists)
    finish_prediction(args, d, cands, ce_scores, hybrid_scores, delta)


def finish_prediction(args, d, cands, ce_scores, hybrid_scores, delta):
    """Use original hybrid scores in fusion so metadata contributes once to the final score."""
    from src.rerank import fuse, reorder
    scores = fuse(ce_scores, hybrid_scores, args.lam)
    scores = scores + delta
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite prediction scores")
    write_submission(Path(args.work) / "submission.csv", d["te_qid"], d["item_ids"], reorder(cands, scores))


def stage_all(args):
    """Run the stages in order, reusing available checkpoints."""
    for stage in ("mlm", "dense", "ce", "predict"):
        log(f"===== {stage} =====")
        seed_everything()  # Match the seed used when running this stage separately.
        STAGES[stage](args)


STAGES = {"data": stage_data, "bm25": stage_bm25, "mlm": stage_mlm, "dense": stage_dense, "hybrid": stage_hybrid, "ce": stage_ce,
          "meta": stage_meta, "predict": stage_predict, "all": stage_all}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--work", default=str(WORK_DIR), help="results are written here (and checkpoints, unless --models is given)")
    p.add_argument("--models", default="", help="checkpoint folder (mlm, dense, ce, meta); default: --work")
    p.add_argument("--no_grad_ckpt", action="store_true", help="faster but needs more GPU memory")
    p.add_argument("--mlm_epochs", type=int, default=2)
    p.add_argument("--mlm_lr", type=float, default=2e-5)
    p.add_argument("--mlm_batch", type=int, default=32)
    p.add_argument("--init", default="", help="dense and ce: checkpoint to start from (default <models>/ckpt_mlm)")
    p.add_argument("--dense_epochs", type=int, default=2)
    p.add_argument("--dense_lr", type=float, default=1e-5)
    p.add_argument("--dense_batch", type=int, default=32)
    p.add_argument("--temp", type=float, default=0.05, help="InfoNCE temperature")
    p.add_argument("--bm25", choices=sorted(PRESETS), default="tuned", help="BM25 setting (see src/bm25.py)")
    p.add_argument("--w", type=float, default=0.85, help="hybrid: weight of the dense score (BM25 gets 1 - w)")
    p.add_argument("--ce_epochs", type=int, default=2)
    p.add_argument("--ce_lr", type=float, default=1e-5)
    p.add_argument("--ce_queries", type=int, default=5, help="CE: queries per training step")
    p.add_argument("--ce_group", type=int, default=6, help="CE: items per query in the listwise loss (1 gold + group-1 negatives)")
    p.add_argument("--ce_pool", type=int, default=45, help="CE: number of dense negatives after removing gold")
    p.add_argument("--no_select", action="store_true",
                   help="Disable sentence selection during training and save this setting for inference.")
    p.add_argument("--K", type=int, default=45, help="candidates passed to the cross-encoder")
    p.add_argument("--lam", type=float, default=0.7, help="fusion: weight of the cross-encoder score (first stage gets 1 - lam)")
    args = p.parse_args()
    seed_everything()
    STAGES[args.stage](args)


if __name__ == "__main__":
    main()
