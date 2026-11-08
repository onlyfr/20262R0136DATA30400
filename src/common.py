"""Shared basics: constants, data loading / cleaning / split."""
import html
import json
import re
from pathlib import Path

import numpy as np

SEED = 42
N_VAL = 2000

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset"
WORK_DIR = ROOT / "outputs"          # checkpoints and reports (git-ignored)


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ data
_VIDEO = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")
_TAG = re.compile(r"<[^>]*>")
_SPACE = re.compile(r"\s+")


def clean_text(s):
    """Unescape HTML, drop [[VIDEOID:..]] markers and tags (e.g. <br />), squeeze whitespace."""
    if not s:
        return ""
    s = html.unescape(str(s))
    s = _VIDEO.sub(" ", s)
    s = _TAG.sub(" ", s)
    return _SPACE.sub(" ", s).strip()


def item_text(item):
    """Item description used by every model: title + store + features + description."""
    parts = [clean_text(item.get(k)) for k in ("title", "store", "features", "description")]
    return " ".join(p for p in parts if p)


def _read_json(name):
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def load_data():
    """Returns a dict:
        item_ids, docs                     catalog (50k items) and their texts
        tr_rev, tr_gold, tr_qid, tr_cat    train queries: 5 cleaned reviews, gold item index, query id, category path
        te_rev, te_qid                     test queries
        fit, val                           indices into the train queries; val = the last N_VAL of a
                                           RandomState(SEED) permutation (held out from every training step)
    """
    catalog, train, test = _read_json("catalog.json"), _read_json("train_gold.json"), _read_json("test_queries.json")
    item_ids = [c["item_id"] for c in catalog]
    id2idx = {i: k for k, i in enumerate(item_ids)}
    perm = np.random.RandomState(SEED).permutation(len(train))
    return dict(
        item_ids=item_ids,
        docs=[item_text(c) for c in catalog],
        tr_rev=[[clean_text(r["text"]) for r in q["reviews"]] for q in train],
        tr_gold=np.array([id2idx[q["item_id"]] for q in train], dtype=np.int64),
        tr_qid=[q["query_id"] for q in train],
        tr_cat=[q["category_path"] for q in train],
        te_rev=[[clean_text(r["text"]) for r in q["reviews"]] for q in test],
        te_qid=[q["query_id"] for q in test],
        fit=np.sort(perm[: len(train) - N_VAL]),
        val=np.sort(perm[len(train) - N_VAL:]),
    )


# ------------------------------------------------------------------ ranking helpers
def zrow(x):
    """z-score every row (one query's scores over all candidates)."""
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def topk_indices(scores, k):
    """Indices of the k largest scores per row, best first."""
    idx = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, idx, 1), axis=1, kind="stable")
    return np.take_along_axis(idx, order, 1)


def recall(top, gold, k):
    """Fraction of queries whose gold item is within the first k of `top`."""
    return float((top[:, :k] == gold[:, None]).any(axis=1).mean())
