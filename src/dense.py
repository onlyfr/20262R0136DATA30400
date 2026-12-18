"""Train a shared RoBERTa encoder and combine dense retrieval with BM25."""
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


# helpers
def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


# text packing
def water_fill(lens, budget):
    """Divide the budget among reviews and redistribute unused tokens from shorter reviews."""
    caps, left = [0] * len(lens), max(budget, 0)
    for r, i in enumerate(np.argsort(lens, kind="stable")):
        caps[i] = min(lens[i], left // (len(lens) - r))
        left -= caps[i]
    return caps


def concat_reviews(tok, rev_list, max_len=QUERY_LEN, fill=False):
    """Pack reviews with separators and pad the batch. Enable fill to redistribute unused space."""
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


# domain-adaptive MLM
def mask_tokens(ids, mask, special_ids, vocab_size, mask_id, rng, prob=0.15):
    """Select eligible tokens for prediction with probability prob.
    Mask 80% of selected tokens, replace 10% at random and leave 10% unchanged.
    The loss ignores positions labeled -100."""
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
    """Adapt the encoder using catalog text, training-split reviews and unlabeled test reviews.
    Shuffle reviews within each query and exclude validation queries."""
    out = Path(out)
    if (out / "model.safetensors").exists():
        log(f"Reusing MLM checkpoint at {out}. Skipping MLM training.")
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
        """Interleave query and product batches so each example appears once per epoch."""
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
    # Downstream models only need the encoder.
    model.base_model.save_pretrained(out)
    tok.save_pretrained(out)
    log(f"saved MLM-adapted encoder: {out}")


# bi-encoder
def embed(model, ids, mask):
    """Average non-padding token representations and normalize each vector."""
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
    """Group products by their most specific category to supply similar in-batch negatives.
    Shuffle leftover examples into extra batches and retain the final partial batch."""
    if not 0 < per_leaf <= batch or batch % per_leaf:
        raise ValueError("Batch size must be a positive multiple of per_leaf")
    chunks_per_batch = batch // per_leaf
    by_leaf = {}
    for i in rng.permutation(fit):
        by_leaf.setdefault(leaves[i], []).append(i)
    chunks = [np.array(q[s: s + per_leaf]) for q in by_leaf.values() for s in range(0, len(q) - per_leaf + 1, per_leaf)]
    order = rng.permutation(len(chunks))
    batches = [np.concatenate([chunks[j] for j in order[s: s + chunks_per_batch]])
               for s in range(0, len(order) - chunks_per_batch + 1, chunks_per_batch)]
    # Copy the RNG state so leftover sampling cannot change next epoch's leaf groups.
    extra_rng = np.random.RandomState(SEED)
    extra_rng.set_state(rng.get_state())
    leaf_count = len(batches)
    used = np.concatenate(batches) if batches else np.empty(0, dtype=np.int64)
    remaining = extra_rng.permutation(np.setdiff1d(fit, used))
    full, tail = divmod(len(remaining), batch)
    if full:
        slots = set(extra_rng.choice(leaf_count + full, full, replace=False))
        leaf_iter = iter(batches)
        extras = iter(remaining[:full * batch].reshape(full, batch))
        batches = [next(extras) if i in slots else next(leaf_iter) for i in range(leaf_count + full)]
    if tail:
        batches.append(remaining[-tail:])
    stats = dict(batches=len(batches), leaf_batches=leaf_count, extra=len(remaining),
                 used=sum(map(len, batches)), dropped=0, leaves=len(by_leaf),
                 distinct_leaves=float(np.mean([len({leaves[i] for i in b}) for b in batches])))
    return batches, stats


def load_dense_encoder(init):
    log(f"Dense initialization: {init}")
    return AutoTokenizer.from_pretrained(init), AutoModel.from_pretrained(init)


def train_dense(d, init, out, epochs=2, lr=1e-5, batch=32, temp=0.05, grad_ckpt=True, per_leaf=8):
    """Train with in-batch contrastive loss. Category paths determine only the batch composition."""
    out = Path(out)
    if (out / "model.safetensors").exists():
        log(f"Reusing dense checkpoint at {out}. Skipping dense training.")
        return
    device = get_device()
    tok, model = load_dense_encoder(init)
    model = model.to(device)
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rng = np.random.RandomState(SEED)

    plans = []
    for epoch in range(epochs):
        plan, st = leaf_batches(d["fit"], d["tr_cat"], rng, batch, per_leaf)
        plans.append(plan)
        log(f"Dense epoch {epoch + 1}: {len(plan)} batches | {st['leaf_batches']} leaf batches | "
            f"{st['extra']} leftover queries | used {st['used']}/{len(d['fit'])} | last batch {len(plan[-1])}")
    total = sum(len(p) for p in plans)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    log(f"dense: {total} steps ({len(plans[0])}/epoch) x batch {batch}, lr {lr}, temperature {temp} | device {device}")

    t0 = time.time()
    for epoch, plan in enumerate(plans):
        model.train()
        running, n = 0.0, 0
        for step, idx in enumerate(plan):
            q = embed_queries(model, tok, [d["tr_rev"][i] for i in idx], device, fill=True)
            v = embed_docs(model, tok, [d["docs"][j] for j in d["tr_gold"][idx]], device)
            loss = F.cross_entropy(q @ v.T / temp, torch.arange(len(idx), device=device))      # Matching pairs lie on the diagonal.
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
    (out / "dense_config.json").write_text('{"waterfill": true}')      # Reuse the training token allocation at inference.
    log(f"saved bi-encoder: {out} ({time.time() - t0:.0f}s)")


class DenseRetriever:
    """Cache item embeddings by model weights, product text and token limit."""

    def __init__(self, ckpt, docs, batch=256):
        self.device = get_device()
        self.tok = AutoTokenizer.from_pretrained(str(ckpt))
        self.model = AutoModel.from_pretrained(str(ckpt)).to(self.device).eval()
        cfg = Path(ckpt) / "dense_config.json"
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
        # Batch similar lengths together to reduce padding.
        order = np.argsort([-len(x if isinstance(x, str) else " ".join(x)) for x in items], kind="stable")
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


# hybrid first stage
class HybridRetriever:
    """Combine dense and BM25 scores after standardizing each over the catalog for each query."""

    def __init__(self, dense, bm25, w=0.85):
        self.dense, self.bm25, self.w = dense, bm25, w

    def parts(self, rev_lists):
        """Return dense and BM25 scores with one row per query."""
        return self.dense.scores(rev_lists), self.bm25.scores([query_text(r) for r in rev_lists])

    @staticmethod
    def mix(dense_scores, bm25_scores, w):
        return w * zrow(dense_scores) + (1 - w) * zrow(bm25_scores)

    def search(self, rev_lists, k, chunk=500):
        """Return product indices and hybrid scores in descending score order."""
        cands, scores = [], []
        for s in range(0, len(rev_lists), chunk):
            mixed = self.mix(*self.parts(rev_lists[s: s + chunk]), self.w)
            top = topk_indices(mixed, k)
            cands.append(top)
            scores.append(np.take_along_axis(mixed, top, 1))
        return np.vstack(cands), np.vstack(scores)
