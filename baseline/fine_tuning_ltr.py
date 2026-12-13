"""Baseline 3: bert-base-uncased bi-encoder fine-tuned with a listwise ranking loss."""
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
            loss = F.cross_entropy(q @ v.T / TEMP, torch.arange(len(idx), device=device))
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


def run(out_dir=HERE.parent / "outputs_baseline" / "fine_tuning_ltr"):
    seed_everything()
    d = load_data()
    ckpt = Path(out_dir) / "ckpt"
    train(d, ckpt)
    evaluate(ckpt, d, "fine-tuning with learning-to-rank", out_dir)


if __name__ == "__main__":
    run()
