"""Cross-encoder reranker and score fusion.

Differences from BERT (the backbone is now RoBERTa-base, see src/dense.py):
  - Input layout <s> review_1 </s> ... review_n </s> item </s>: the same positions as BERT's [CLS] ... [SEP] item [SEP].
    (RoBERTa's own pair format puts a double </s></s> between two segments; it is not used here.)
  - RoBERTa has a single token type (config.type_vocab_size == 1).  `pack_pairs` still builds token_type_ids (0 for the reviews,
    1 for the item, as BERT needs them), but `logits` passes them to the encoder only when the model has more than one type.
  - The classification head reads the hidden state of the first token (<s> for RoBERTa, [CLS] for BERT).
"""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from src.common import SEED, log, zrow
from src.dense import autocast, get_device

QUERY_LEN = 320        # token budget of the reviews block: [CLS], the reviews and their [SEP]s
DOC_LEN = 191          # token budget of the item; with its [SEP] a pair is at most 512 tokens (RoBERTa's limit)


# ------------------------------------------------------------------ input
def tokenize_all(tok, texts, max_len, chunk=2000):
    ids = []
    for s in range(0, len(texts), chunk):
        ids += tok(list(texts[s: s + chunk]), add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
    return ids


def review_tokens(tok, rev_lists):
    """Per query: the token-id lists of its non-empty reviews."""
    flat = tokenize_all(tok, [r for revs in rev_lists for r in revs], QUERY_LEN)
    out, pos = [], 0
    for revs in rev_lists:
        out.append([t for t in flat[pos: pos + len(revs)] if t])
        pos += len(revs)
    return out


def water_fill(lens, budget):
    """Token cap per review: the shortest reviews keep all their tokens, the others share what is left equally."""
    caps, left = [0] * len(lens), max(budget, 0)
    for r, i in enumerate(np.argsort(lens, kind="stable")):
        caps[i] = min(lens[i], left // (len(lens) - r))
        left -= caps[i]
    return caps


def pack_pairs(tok, pairs):
    """[CLS] review_1 [SEP] ... review_n [SEP] item [SEP] for every (review token lists, item token list) pair.
    The reviews share the QUERY_LEN budget by water-filling (a short review leaves its unused share to the longer ones);
    token types are 0 for the reviews and 1 for the item.
    Returns padded (input_ids, attention_mask, token_type_ids) as int64 numpy arrays."""
    seqs, types = [], []
    for revs, doc in pairs:
        caps = water_fill([len(r) for r in revs], QUERY_LEN - 1 - len(revs))
        ids = [tok.cls_token_id]
        for r, cap in zip(revs, caps):
            ids += r[:cap] + [tok.sep_token_id]
        if not revs:
            ids.append(tok.sep_token_id)
        item = doc + [tok.sep_token_id]
        seqs.append(ids + item)
        types.append([0] * len(ids) + [1] * len(item))
    width = max(len(s) for s in seqs)
    ids = np.full((len(seqs), width), tok.pad_token_id, dtype=np.int64)
    mask = np.zeros((len(seqs), width), dtype=np.int64)
    tt = np.zeros((len(seqs), width), dtype=np.int64)
    for k, (s, t) in enumerate(zip(seqs, types)):
        ids[k, : len(s)] = s
        mask[k, : len(s)] = 1
        tt[k, : len(t)] = t
    assert ids.shape[1] <= 512, ids.shape
    return ids, mask, tt


def logits(enc, head, batch, device):
    ids, mask, tt = (torch.as_tensor(x, device=device) for x in batch)
    with autocast(device):
        # BERT version (token types always passed; fails on RoBERTa, whose type vocabulary has size 1):
        # cls = enc(input_ids=ids, attention_mask=mask, token_type_ids=tt).last_hidden_state[:, 0]
        kw = {"token_type_ids": tt} if enc.config.type_vocab_size > 1 else {}        # RoBERTa has a single token type
        cls = enc(input_ids=ids, attention_mask=mask, **kw).last_hidden_state[:, 0]
    return head(cls.float()).squeeze(-1)


# ------------------------------------------------------------------ training
def mine_negatives(dense, d, pool=30):
    """For every fit query: the `pool` items the bi-encoder ranks highest after the gold item (hard negatives)."""
    fit = d["fit"]
    top = dense.search([d["tr_rev"][i] for i in fit], pool + 1)
    return np.array([[x for x in row if x != g][:pool] for row, g in zip(top, d["tr_gold"][fit])], dtype=np.int64)


def train_ce(d, init, out, negs, epochs=2, lr=2e-5, queries_per_step=8, group=4, grad_ckpt=True):
    """Cross-encoder (BERT from `init` + linear head on [CLS]).  Every query is shown with its gold item and group-1 hard
    negatives drawn from negs[query]; a softmax over these `group` scores is trained to pick the gold item (listwise loss)."""
    out = Path(out)
    if (out / "head.pt").exists():
        log(f"{out} already exists, skipping CE training (delete it to retrain)")
        return
    device = get_device()
    tok = AutoTokenizer.from_pretrained(str(init))
    enc = AutoModel.from_pretrained(str(init)).to(device)
    head = torch.nn.Linear(enc.config.hidden_size, 1).to(device)
    if grad_ckpt:
        enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    fit, gold = d["fit"], d["tr_gold"][d["fit"]]
    docs = tokenize_all(tok, d["docs"], DOC_LEN)
    revs = review_tokens(tok, [d["tr_rev"][i] for i in fit])
    rng = np.random.RandomState(SEED)
    params = list(enc.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = len(fit) // queries_per_step
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps * epochs), steps * epochs)
    log(f"CE: {epochs} epochs x {steps} steps, {queries_per_step} queries x {group} items per step, lr {lr} | device {device}")

    t0 = time.time()
    for epoch in range(epochs):
        enc.train()
        order = rng.permutation(len(fit))
        running, hits, n = 0.0, 0.0, 0
        for step in range(steps):
            pairs = []
            for j in order[step * queries_per_step: (step + 1) * queries_per_step]:
                items = [int(gold[j])] + [int(x) for x in rng.choice(negs[j], group - 1, replace=False)]
                pairs += [(revs[j], docs[it]) for it in items]               # the gold item comes first
            scores = logits(enc, head, pack_pairs(tok, pairs), device).view(-1, group)
            loss = F.cross_entropy(scores, torch.zeros(len(scores), dtype=torch.long, device=device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            hits += (scores.argmax(1) == 0).float().mean().item()
            n += 1
            if (step + 1) % 200 == 0:
                log(f"  epoch {epoch + 1}/{epochs} step {step + 1}/{steps} loss {running / n:.4f} gold-first {hits / n:.3f} ({time.time() - t0:.0f}s)")
                running, hits, n = 0.0, 0.0, 0

    out.mkdir(parents=True, exist_ok=True)
    enc.save_pretrained(out)
    tok.save_pretrained(out)
    torch.save(head.state_dict(), out / "head.pt")
    log(f"saved cross-encoder: {out} ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ inference and fusion
class CEScorer:
    """Scores (query, candidate item) pairs with a trained cross-encoder."""

    def __init__(self, ckpt, docs):
        self.device = get_device()
        self.tok = AutoTokenizer.from_pretrained(str(ckpt))
        self.enc = AutoModel.from_pretrained(str(ckpt)).to(self.device).eval()
        self.head = torch.nn.Linear(self.enc.config.hidden_size, 1).to(self.device)
        self.head.load_state_dict(torch.load(Path(ckpt) / "head.pt", map_location=self.device))
        self.docs = tokenize_all(self.tok, docs, DOC_LEN)

    @torch.no_grad()
    def score(self, cands, rev_lists, queries_per_batch=8, pair_batch=200):
        """cands: (n_queries, K) item indices.  Returns the (n_queries, K) cross-encoder scores."""
        revs = review_tokens(self.tok, rev_lists)
        out = np.empty(cands.shape, dtype=np.float32)
        for s in range(0, len(rev_lists), queries_per_batch):
            qs = range(s, min(s + queries_per_batch, len(rev_lists)))
            pairs = [(revs[j], self.docs[it]) for j in qs for it in cands[j]]
            scores = [logits(self.enc, self.head, pack_pairs(self.tok, pairs[a: a + pair_batch]), self.device).cpu().numpy()
                      for a in range(0, len(pairs), pair_batch)]
            out[s: s + len(qs)] = np.concatenate(scores).reshape(len(qs), cands.shape[1])
        return out


def fuse(ce_scores, first_stage_scores, lam):
    """lam * z(CE) + (1 - lam) * z(first-stage score), z-scored per query inside its candidate list."""
    return lam * zrow(ce_scores) + (1 - lam) * zrow(first_stage_scores)


def reorder(cands, scores):
    """Candidates sorted by `scores`, best first."""
    return np.take_along_axis(cands, np.argsort(-scores, axis=1, kind="stable"), 1)
