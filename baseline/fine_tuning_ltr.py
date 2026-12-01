"""Baseline 3: fine-tuning with learning-to-rank.  Run from anywhere:  python baseline/fine_tuning_ltr.py

bert-base-uncased as the bi-encoder of baseline 2 (same query / item packing, mean pooling, cosine), fine-tuned on the 18,000 fit
queries with a listwise ranking loss: for every query of a batch the items of all queries in the batch are ranked, and a softmax
over their scores is trained to put the query's own gold item first (cross-entropy over the batch = InfoNCE, temperature 0.05).
Plain recipe: random batches of 32 queries, 2 epochs, lr 2e-5, no MLM adaptation, no hard-negative batches, no BM25.
Prints Recall@k on the validation queries and writes baseline/outputs/fine_tuning_ltr/<STUDENT_ID>_final.csv for Kaggle."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from dense_retrieval import BACKBONE, evaluate
from main import seed_everything
from src.common import SEED, load_data, log
from src.dense import embed_docs, embed_queries, get_device

EPOCHS, BATCH, LR, TEMP = 2, 32, 2e-5, 0.05


def train(d, out):
    """Fine-tune on the fit queries and save the encoder to `out` (skipped when it already exists)."""
    out = Path(out)
    if (out / "model.safetensors").exists():
        log(f"{out} already exists, skipping training (delete it to retrain)")
        return
    device = get_device()
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    model = AutoModel.from_pretrained(BACKBONE).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    fit, gold = d["fit"], d["tr_gold"][d["fit"]]
    rng = np.random.RandomState(SEED)
    steps = len(fit) // BATCH
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps * EPOCHS), steps * EPOCHS)
    log(f"fine-tuning {BACKBONE}: {EPOCHS} epochs x {steps} steps, batch {BATCH}, lr {LR}, temperature {TEMP} | device {device}")
    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(len(fit))
        running = 0.0
        for step in range(steps):
            idx = order[step * BATCH: (step + 1) * BATCH]
            q = embed_queries(model, tok, [d["tr_rev"][fit[j]] for j in idx], device)
            v = embed_docs(model, tok, [d["docs"][gold[j]] for j in idx], device)
            loss = F.cross_entropy(q @ v.T / TEMP, torch.arange(len(idx), device=device))     # query i ranks item i first
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            if (step + 1) % 100 == 0:
                log(f"  epoch {epoch + 1}/{EPOCHS} step {step + 1}/{steps} loss {running / 100:.4f}")
                running = 0.0
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    log(f"saved {out}")


def run(out_dir=HERE / "outputs" / "fine_tuning_ltr"):
    seed_everything()
    d = load_data()
    ckpt = Path(out_dir) / "ckpt"
    train(d, ckpt)
    evaluate(ckpt, d, "fine-tuning with learning-to-rank", out_dir)


if __name__ == "__main__":
    run()
