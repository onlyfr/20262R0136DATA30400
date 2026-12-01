"""Bi-encoder side of the pipeline: shared text packing, the domain-adaptive MLM, the bi-encoder and the hybrid first stage.

Backbone: FacebookAI/roberta-large (`BASE` below).  What matters about RoBERTa in this file:
  - Special tokens are <s> (tok.cls_token_id), </s> (tok.sep_token_id), <mask> and <pad>.  The code reads them from the tokenizer,
    so "[CLS] r1 [SEP] r2 [SEP] ..." in the docstrings below means <s> r1 </s> r2 </s> ... .
  - The tokenizer is a case-sensitive byte-level BPE (vocabulary 50,265); QUERY_LEN / DOC_LEN count BPE tokens.
  - RoBERTa was pre-trained without next-sentence prediction and has a single token type, so no token_type_ids are used anywhere.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer, get_linear_schedule_with_warmup

from src.bm25 import query_text
from src.common import SEED, log, topk_indices, zrow

BASE = "FacebookAI/roberta-large"
QUERY_LEN = 512        # token budget of the 5 concatenated reviews
DOC_LEN = 256          # token budget of an item text


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


# ------------------------------------------------------------------ helpers
def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ text packing
def water_fill(lens, budget):
    """Token cap per review: the shortest reviews keep all their tokens, the others share what is left equally."""
    caps, left = [0] * len(lens), max(budget, 0)
    for r, i in enumerate(np.argsort(lens, kind="stable")):
        caps[i] = min(lens[i], left // (len(lens) - r))
        left -= caps[i]
    return caps


def concat_reviews(tok, rev_list, max_len=QUERY_LEN, fill=False):
    """[CLS] r1 [SEP] r2 [SEP] ... for every query (a list of reviews).
    fill=False: every non-empty review gets an equal share of the max_len token budget, so one long review cannot push the others out.
    fill=True : water-fill -- short reviews keep all their tokens and the budget they leave unused goes to the longer reviews.
    Returns padded (input_ids, attention_mask) as int64 numpy arrays.
    (RoBERTa: <s> r1 </s> r2 </s> ...; the special tokens come from the tokenizer.)"""
    seqs = []
    for reviews in rev_list:
        rs = [r for r in reviews if r] or [""]
        if fill:
            pieces = tok(rs, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
            caps = water_fill([len(p) for p in pieces], max_len - 1 - len(rs))
            pieces = [p[:c] for p, c in zip(pieces, caps)]
        else:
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
    """Masked-LM masking: 15% of the real tokens are selected; of those 80% -> [MASK], 10% -> random token, 10% unchanged.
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


def train_mlm(d, out, epochs=2, lr=5e-5, batch=32, grad_ckpt=True):
    """Continue the masked-LM pre-training of the backbone on the provided text only (no labels, no external data).
    Corpus: reviews of the fit queries and of the test queries, each as one 5-review concatenation (review order shuffled
    every time), plus all 50k item texts.  Validation reviews are never used.  The test reviews are unlabeled text; no test label and no
    comparison between test queries is involved.  Saves the encoder to `out`."""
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
        return plan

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


# ------------------------------------------------------------------ bi-encoder
def embed(model, ids, mask):
    """Mean-pooled last hidden layer, L2-normalised.  ids / mask: tensors on the model's device."""
    with autocast(ids.device):
        h = model(input_ids=ids, attention_mask=mask).last_hidden_state
    m = mask.unsqueeze(-1).float()
    return F.normalize((h.float() * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1)


def embed_queries(model, tok, rev_lists, device, fill=False):
    ids, mask = concat_reviews(tok, rev_lists, fill=fill)
    return embed(model, torch.as_tensor(ids, device=device), torch.as_tensor(mask, device=device))


def embed_docs(model, tok, texts, device):
    ids, mask = encode_docs(tok, texts)
    return embed(model, torch.as_tensor(ids, device=device), torch.as_tensor(mask, device=device))


def leaf_batches(fit, leaves, rng, batch=32, per_leaf=8):
    """One epoch of batches in which most in-batch negatives are siblings (items of the same product category).

    A "leaf" is the last node of a query's category path (e.g. "Kitchen & Dining > ... > Cups, Mugs, & Saucers"; the whole
    path string identifies it).  Procedure: shuffle the fit queries, collect them per leaf, cut every leaf's list into
    chunks of exactly `per_leaf` queries (a leaf's last, smaller remainder is dropped for this epoch), shuffle all chunks and
    put `batch // per_leaf` chunks into a batch.  So a batch = batch/per_leaf leaves x per_leaf queries (32 = 4 x 8),
    all chunk combinations random.  The dropped queries differ from epoch to epoch.  Returns (batches, stats)."""
    chunks_per_batch = batch // per_leaf
    by_leaf = {}
    for i in rng.permutation(fit):
        by_leaf.setdefault(leaves[i], []).append(i)
    chunks = [np.array(q[s: s + per_leaf]) for q in by_leaf.values() for s in range(0, len(q) - per_leaf + 1, per_leaf)]
    order = rng.permutation(len(chunks))
    batches = [np.concatenate([chunks[j] for j in order[s: s + chunks_per_batch]])
               for s in range(0, len(order) - chunks_per_batch + 1, chunks_per_batch)]
    stats = dict(leaves=len(by_leaf), batches=len(batches), used=len(batches) * batch, dropped=len(fit) - len(batches) * batch,
                 distinct_leaves=float(np.mean([len({leaves[i] for i in b}) for b in batches])))
    return batches, stats


def train_dense(d, init, out, epochs=2, lr=2e-5, batch=32, temp=0.05, grad_ckpt=True, per_leaf=8):
    """Bi-encoder: query = the 5 concatenated reviews, doc = the gold item's text, one shared encoder (started from `init`).
    InfoNCE with in-batch negatives: every other item in the batch is a negative for a query.  The batches are built by
    `leaf_batches`: groups of `per_leaf` queries from one product category, so the in-batch negatives are mostly items of
    the same or sibling categories (hard negatives), not random items that any model separates trivially.  All gold item ids
    are distinct, so no item appears twice in a batch; near-identical products listed under different ids can still act as
    (unavoidable) false negatives.  Category paths are used only here, to form training batches (test queries have none)."""
    out = Path(out)
    if (out / "model.safetensors").exists():
        log(f"{out} already exists, skipping training (delete it to retrain)")
        return
    device = get_device()
    tok = AutoTokenizer.from_pretrained(init)
    model = AutoModel.from_pretrained(init).to(device)
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rng = np.random.RandomState(SEED)

    plans = []
    for epoch in range(epochs):
        plan, st = leaf_batches(d["fit"], d["tr_cat"], rng, batch, per_leaf)
        plans.append(plan)
        log(f"epoch {epoch + 1} batches: {st['batches']} x {batch} = {batch // per_leaf} leaves x {per_leaf} queries | "
            f"{st['leaves']} leaves in fit | {st['distinct_leaves']:.2f} distinct leaves per batch (mean) | "
            f"used {st['used']} of {len(d['fit'])} fit queries, dropped {st['dropped']} (leaf remainders, unfilled last batch)")
    total = sum(len(p) for p in plans)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    log(f"dense: {total} steps ({len(plans[0])}/epoch) x batch {batch}, lr {lr}, temperature {temp} | device {device}")

    t0 = time.time()
    for epoch, plan in enumerate(plans):
        model.train()
        running, n = 0.0, 0
        for step, idx in enumerate(plan):
            q = embed_queries(model, tok, [d["tr_rev"][i] for i in idx], device, fill=True)      # same packing as inference
            v = embed_docs(model, tok, [d["docs"][j] for j in d["tr_gold"][idx]], device)
            loss = F.cross_entropy(q @ v.T / temp, torch.arange(len(idx), device=device))      # query i should pick item i
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            n += 1
            if (step + 1) % 50 == 0 or step + 1 == len(plan):
                log(f"  epoch {epoch + 1}/{epochs} step {step + 1}/{len(plan)} loss {running / n:.4f} ({time.time() - t0:.0f}s)")
                running, n = 0.0, 0

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    log(f"saved bi-encoder: {out} ({time.time() - t0:.0f}s)")


class DenseRetriever:
    """A trained bi-encoder with the 50k item vectors precomputed.  The vectors are cached in the checkpoint folder under a name
    that contains a fingerprint of the weights, the item texts (and their order) and the token limit, so a changed model or
    changed data can never pick up an old cache."""

    def __init__(self, ckpt, docs, batch=256):
        self.device = get_device()
        self.tok = AutoTokenizer.from_pretrained(str(ckpt))
        self.model = AutoModel.from_pretrained(str(ckpt)).to(self.device).eval()
        cfg = Path(ckpt) / "dense_config.json"      # {"waterfill": true}: pack the query with water-fill (see concat_reviews); absent = equal shares
        self.fill = bool(json.loads(cfg.read_text()).get("waterfill", False)) if cfg.exists() else False
        h = hashlib.md5(md5_file(Path(ckpt) / "model.safetensors").encode())
        h.update(str(DOC_LEN).encode())
        for t in docs:
            h.update(t.encode("utf-8"))
            h.update(b"\0")
        cache = Path(ckpt) / f"doc_emb_{h.hexdigest()[:12]}.npy"
        if cache.exists():
            self.doc_emb = np.load(cache)
        else:
            self.doc_emb = self._encode(docs, embed_docs, batch)
            np.save(cache, self.doc_emb)

    @torch.no_grad()
    def _encode(self, items, embed_fn, batch):
        order = np.argsort([-len(x if isinstance(x, str) else " ".join(x)) for x in items], kind="stable")       # long first: less padding
        out = np.zeros((len(items), self.model.config.hidden_size), dtype=np.float32)
        for s in range(0, len(items), batch):
            idx = order[s: s + batch]
            out[idx] = embed_fn(self.model, self.tok, [items[i] for i in idx], self.device).cpu().numpy()
        return out

    def query_vectors(self, rev_lists, batch=64):
        return self._encode(rev_lists, lambda m, t, x, dev: embed_queries(m, t, x, dev, fill=self.fill), batch)

    def scores(self, rev_lists):
        """Cosine similarities, shape (len(rev_lists), n_items)."""
        return self.query_vectors(rev_lists) @ self.doc_emb.T

    def search(self, rev_lists, k, chunk=500):
        return np.vstack([topk_indices(self.scores(rev_lists[s: s + chunk]), k) for s in range(0, len(rev_lists), chunk)])


# ------------------------------------------------------------------ hybrid first stage
class HybridRetriever:
    """First stage: dense cosine and BM25 are each z-scored per query over the whole 50k pool, then mixed:
        score = w * z(dense) + (1 - w) * z(BM25)
    z-scoring puts the two very differently scaled scores on one scale before they are added."""

    def __init__(self, dense, bm25, w=0.85):
        self.dense, self.bm25, self.w = dense, bm25, w

    def parts(self, rev_lists):
        """Raw dense and BM25 score matrices (len(rev_lists), n_items)."""
        return self.dense.scores(rev_lists), self.bm25.scores([query_text(r) for r in rev_lists])

    @staticmethod
    def mix(dense_scores, bm25_scores, w):
        return w * zrow(dense_scores) + (1 - w) * zrow(bm25_scores)

    def search(self, rev_lists, k, chunk=500):
        """Top-k candidates per query by the mixed score: (item indices, their mixed scores), both (len(rev_lists), k), best first."""
        cands, scores = [], []
        for s in range(0, len(rev_lists), chunk):
            mixed = self.mix(*self.parts(rev_lists[s: s + chunk]), self.w)
            top = topk_indices(mixed, k)
            cands.append(top)
            scores.append(np.take_along_axis(mixed, top, 1))
        return np.vstack(cands), np.vstack(scores)
