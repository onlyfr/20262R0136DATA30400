"""Cross-encoder reranker and score fusion.

Backbone: RoBERTa-large (`BASE` in src/dense.py); the special tokens are read from the tokenizer.
  - Input layout <s> review_1 </s> ... review_n </s> item </s>.  (RoBERTa's own pair format puts a double </s></s> between two
    segments; it is not used here.)
  - RoBERTa has a single token type (config.type_vocab_size == 1).  `pack_pairs` still builds token_type_ids (0 for the reviews,
    1 for the item), but `logits` passes them to the encoder only when the model has more than one type.
  - The classification head reads the hidden state of the first token (<s>).

Reviews block of a pair (QUERY_LEN tokens):
  - `select=False` (main.py --no_select, ablation): every review keeps the first tokens of its water-fill share (`pack_pairs`).
  - `select=True` (default): a query whose reviews do not fit the block lets the sentences of all its reviews compete
    for it, separately for every candidate item: highest IDF-weighted word overlap with the item (per token) first.  Queries that
    fit are unchanged.  A cross-encoder must be used with the setting it was trained with: train_ce stores it in
    <checkpoint>/ce_config.json and CEScorer reads it back, so inference needs no flag.
"""
import json
import math
import re
import time
from collections import Counter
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


def water_fill(lens, budget):
    """Token cap per review: the shortest reviews keep all their tokens, the others share what is left equally."""
    caps, left = [0] * len(lens), max(budget, 0)
    for r, i in enumerate(np.argsort(lens, kind="stable")):
        caps[i] = min(lens[i], left // (len(lens) - r))
        left -= caps[i]
    return caps


SENT_SPLIT, WORD = re.compile(r"(?<=[.!?])(?=\s)"), re.compile(r"[a-z0-9]+")


def item_stats(docs):
    """For sentence selection: the word set of every item, the IDF of every catalog word and the IDF of an unseen word."""
    words = [set(WORD.findall(t.lower())) for t in docs]
    df = Counter(w for s in words for w in s)
    return words, {w: math.log(len(words) / c) for w, c in df.items()}, math.log(len(words))


def review_blocks(tok, rev_lists, stats=None):
    """Per query: (needs_selection, token lists of its non-empty reviews, sentences of every review or None).
    A query needs selection when the water-fill caps cut a review.  Sentences (token ids, [(word, idf)]) are only prepared when
    `stats` (from item_stats) is given, i.e. for select=True; without it every block is just the review tokens."""
    flat = tokenize_all(tok, [r for revs in rev_lists for r in revs], QUERY_LEN)
    kept_q, pos = [], 0
    for revs in rev_lists:
        toks = flat[pos: pos + len(revs)]
        pos += len(revs)
        kept_q.append([(r, t) for r, t in zip(revs, toks) if t])
    if stats is None:
        return [(False, [t for _, t in kept], None) for kept in kept_q]
    _, idf, unseen = stats
    cut_q, pieces = [], []
    for kept in kept_q:
        caps = water_fill([len(t) for _, t in kept], QUERY_LEN - 1 - len(kept))
        cut = any(c < len(t) for (_, t), c in zip(kept, caps))
        cut_q.append(cut)
        pieces.append([[x for x in SENT_SPLIT.split(text) if x.strip()] for text, _ in kept] if cut else None)
    ids = tokenize_all(tok, [x for pq in pieces if pq for pr in pq for x in pr], 10 ** 6)
    out, k = [], 0
    for kept, cut, pq in zip(kept_q, cut_q, pieces):
        sents = None
        if cut:
            sents = []
            for pr in pq:
                row = []
                for x in pr:
                    if ids[k]:
                        row.append((ids[k], [(w, idf.get(w, unseen)) for w in set(WORD.findall(x.lower()))]))
                    k += 1
                sents.append(row)
        out.append((cut, [t for _, t in kept], sents))
    return out


def reviews_for(block, item_words=None):
    """Token lists of the reviews of one (query, item) pair; `item_words` (word set of the item) is needed for blocks that
    need selection.  The sentences are ranked by IDF-weighted overlap with the item per token (ties: reading order), taken
    while they fit the block, the best one that no longer fits is cut to the remaining space; the chosen sentences go back to
    their review in reading order."""
    cut, toks, sents = block
    if not cut:
        return toks
    budget = QUERY_LEN - 1 - len(toks)
    flat = [(r, ids, ws) for r, row in enumerate(sents) for ids, ws in row]
    score = [sum(v for w, v in ws if w in item_words) / len(ids) for _, ids, ws in flat]
    take, used, skipped = {}, 0, []
    for i in sorted(range(len(flat)), key=lambda i: (-score[i], i)):
        n = len(flat[i][1])
        if used + n <= budget:
            take[i], used = flat[i][1], used + n
        else:
            skipped.append(i)
    if used < budget and skipped:
        take[skipped[0]] = flat[skipped[0]][1][: budget - used]
    out = [[] for _ in sents]
    for i in sorted(take):
        out[flat[i][0]] += take[i]
    return [r for r in out if r]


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
        kw = {"token_type_ids": tt} if enc.config.type_vocab_size > 1 else {}        # RoBERTa has a single token type
        cls = enc(input_ids=ids, attention_mask=mask, **kw).last_hidden_state[:, 0]
    return head(cls.float()).squeeze(-1)


# ------------------------------------------------------------------ training
def mine_negatives(dense, d, pool=30):
    """For every fit query: the `pool` items the bi-encoder ranks highest after the gold item (hard negatives)."""
    fit = d["fit"]
    top = dense.search([d["tr_rev"][i] for i in fit], pool + 1)
    return np.array([[x for x in row if x != g][:pool] for row, g in zip(top, d["tr_gold"][fit])], dtype=np.int64)


def ce_select(ckpt):
    """Whether the cross-encoder in `ckpt` was trained with sentence selection (stored by train_ce)."""
    path = Path(ckpt) / "ce_config.json"
    if not path.exists():
        raise SystemExit(f"{path} not found.  It is written by train_ce; for a checkpoint trained without it, create the file by hand "
                         f'(content {{"select": true}} or {{"select": false}}, the setting the cross-encoder was trained with).')
    return bool(json.loads(path.read_text())["select"])


def train_ce(d, init, out, negs, epochs=2, lr=2e-5, queries_per_step=8, group=4, grad_ckpt=True, select=True):
    """Cross-encoder (encoder from `init` + linear head on the first token).  Every query is shown with its gold item and group-1 hard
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
    stats = item_stats(d["docs"]) if select else None
    blocks = review_blocks(tok, [d["tr_rev"][i] for i in fit], stats)
    log(f"CE reviews block: {'sentence selection for ' + str(sum(b[0] for b in blocks)) + ' of ' + str(len(blocks)) + ' queries' if select else 'first tokens of every review'}")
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
                pairs += [(reviews_for(blocks[j], stats[0][it] if select else None), docs[it]) for it in items]   # the gold item comes first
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
    (out / "ce_config.json").write_text(json.dumps({"select": select}))
    log(f"saved cross-encoder: {out} ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ inference and fusion
class CEScorer:
    """Scores (query, candidate item) pairs with a trained cross-encoder."""

    def __init__(self, ckpt, docs):
        self.select = ce_select(ckpt)                    # the setting the cross-encoder was trained with
        self.stats = item_stats(docs) if self.select else None
        self.device = get_device()
        self.tok = AutoTokenizer.from_pretrained(str(ckpt))
        self.enc = AutoModel.from_pretrained(str(ckpt)).to(self.device).eval()
        self.head = torch.nn.Linear(self.enc.config.hidden_size, 1).to(self.device)
        self.head.load_state_dict(torch.load(Path(ckpt) / "head.pt", map_location=self.device))
        self.docs = tokenize_all(self.tok, docs, DOC_LEN)

    @torch.no_grad()
    def score(self, cands, rev_lists, queries_per_batch=8, pair_batch=200):
        """cands: (n_queries, K) item indices.  Returns the (n_queries, K) cross-encoder scores."""
        blocks = review_blocks(self.tok, rev_lists, self.stats)
        out = np.empty(cands.shape, dtype=np.float32)
        for s in range(0, len(rev_lists), queries_per_batch):
            qs = range(s, min(s + queries_per_batch, len(rev_lists)))
            pairs = [(reviews_for(blocks[j], self.stats[0][it] if self.select else None), self.docs[it]) for j in qs for it in cands[j]]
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
