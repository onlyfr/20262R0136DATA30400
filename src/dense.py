"""BERT side of the pipeline: shared text packing and the domain-adaptive MLM."""
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer, get_linear_schedule_with_warmup

from src.common import SEED, log

BASE = "bert-base-uncased"
QUERY_LEN = 512        # token budget of the 5 concatenated reviews
DOC_LEN = 256          # token budget of an item text


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


# ------------------------------------------------------------------ text packing
def concat_reviews(tok, rev_list, max_len=QUERY_LEN):
    """[CLS] r1 [SEP] r2 [SEP] ... for every query (a list of reviews).
    Every non-empty review gets an equal share of the max_len token budget, so one long review cannot push the others out.
    Returns padded (input_ids, attention_mask) as int64 numpy arrays."""
    seqs = []
    for reviews in rev_list:
        rs = [r for r in reviews if r] or [""]
        budget = max(8, (max_len - 1) // len(rs) - 1)
        pieces = tok(rs, add_special_tokens=False, truncation=True, max_length=budget)["input_ids"]
        ids = [tok.cls_token_id]
        for p in pieces:
            ids += p + [tok.sep_token_id]
        seqs.append(ids[:max_len])
    width = max(len(x) for x in seqs)
    ids = np.full((len(seqs), width), tok.pad_token_id, dtype=np.int64)
    mask = np.zeros((len(seqs), width), dtype=np.int64)
    for k, x in enumerate(seqs):
        ids[k, : len(x)] = x
        mask[k, : len(x)] = 1
    return ids, mask


def encode_docs(tok, texts, max_len=DOC_LEN):
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="np")
    return enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64)


# ------------------------------------------------------------------ domain-adaptive MLM
def mask_tokens(ids, mask, special_ids, vocab_size, mask_id, rng, prob=0.15):
    """BERT masking: 15% of the real tokens are selected; of those 80% -> [MASK], 10% -> random token, 10% unchanged.
    Returns (masked ids, labels) with label -100 at positions that are not predicted."""
    ids = ids.copy()
    labels = np.full_like(ids, -100)
    chosen = (mask == 1) & ~np.isin(ids, special_ids) & (rng.rand(*ids.shape) < prob)
    labels[chosen] = ids[chosen]
    r = rng.rand(*ids.shape)
    ids[chosen & (r < 0.8)] = mask_id
    rand = chosen & (r >= 0.8) & (r < 0.9)
    ids[rand] = rng.randint(0, vocab_size, int(rand.sum()))
    return ids, labels


def train_mlm(d, out, epochs=2, lr=5e-5, batch=32, max_steps=0, grad_ckpt=True):
    """Continue BERT's masked-LM pre-training on the provided text only (no labels, no external data).
    Corpus: reviews of the fit queries and of the test queries, each as one 5-review concatenation (review order shuffled
    every time), plus all 50k item texts.  Validation reviews are never used.  Saves the encoder to `out`."""
    out = Path(out)
    if (out / "model.safetensors").exists():
        log(f"{out} already exists, skipping MLM (delete it to retrain)")
        return
    device = get_device()
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForMaskedLM.from_pretrained(BASE).to(device)
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    queries = [d["tr_rev"][i] for i in d["fit"]] + list(d["te_rev"])
    docs = d["docs"]
    log(f"mlm corpus: {len(queries)} review sequences + {len(docs)} item texts | device {device}")
    rng = np.random.RandomState(SEED)
    special = np.array(tok.all_special_ids)

    def epoch_plan():
        """One epoch = every review sequence once (batches of `batch`) and every item once (batches of 2*batch), shuffled together."""
        q = [("q", b) for b in np.array_split(rng.permutation(len(queries)), len(queries) // batch)]
        i = [("d", b) for b in np.array_split(rng.permutation(len(docs)), len(docs) // (2 * batch))]
        plan = q + i
        plan = [plan[k] for k in rng.permutation(len(plan))]
        return plan[:max_steps] if max_steps else plan

    plans = [epoch_plan() for _ in range(epochs)]
    total = sum(len(p) for p in plans)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    log(f"mlm: {total} steps ({len(plans[0])}/epoch) x batch {batch}, lr {lr}")

    for epoch, plan in enumerate(plans):
        model.train()
        t0, running, n = time.time(), 0.0, 0
        for step, (kind, idx) in enumerate(plan):
            if kind == "q":
                ids, mask = concat_reviews(tok, [[queries[i][k] for k in rng.permutation(len(queries[i]))] for i in idx])
            else:
                ids, mask = encode_docs(tok, [docs[i] for i in idx])
            x, y = mask_tokens(ids, mask, special, tok.vocab_size, tok.mask_token_id, rng)
            x, a, y = (torch.as_tensor(v, device=device) for v in (x, mask, y))
            with autocast(device):
                loss = model(input_ids=x, attention_mask=a, labels=y).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            n += 1
            if (step + 1) % 100 == 0 or step + 1 == len(plan):
                log(f"  epoch {epoch + 1}/{epochs} step {step + 1}/{len(plan)} loss {running / n:.4f} ({time.time() - t0:.0f}s)")
                running, n = 0.0, 0

    out.mkdir(parents=True, exist_ok=True)
    model.base_model.save_pretrained(out)          # encoder only; the MLM head is not needed afterwards
    tok.save_pretrained(out)
    log(f"saved MLM-adapted encoder: {out}")
