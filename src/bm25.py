"""Okapi BM25 over the item texts, in two named settings (the reasons for the tuned one are given in the report):
  BASIC - the plain formula (k1 = 1.5);  TUNED - stop words removed, a query term weight of 1 + log(tf) instead of the raw
  count tf, and k1 = 2.  The idf and the length normalisation (b = 0.75) of the document side are the same in both.
`python main.py <stage> --bm25 basic|tuned` selects one (default: tuned).  Each change, and a further variant (an extra
query-side idf factor), can be switched through the constructor arguments; test/official/bm25_ablation.py measures them."""
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from src.common import topk_indices

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text, stop=True):
    """Lower-case alphanumeric tokens without stop words; nothing is stemmed."""
    tokens = _TOKEN.findall(text.lower())
    return [t for t in tokens if t not in ENGLISH_STOP_WORDS] if stop else tokens


def query_text(reviews):
    """A query is its (non-empty) reviews written one after another."""
    return " ".join(r for r in reviews if r)


BASIC = dict(k1=1.5, stop=False, log_tf=False, idf_pow=0.0)     # raw query tf, nothing removed
TUNED = dict(k1=2.0, stop=True, log_tf=True, idf_pow=0.0)       # stop words + log query tf + k1 = 2
PRESETS = {"basic": BASIC, "tuned": TUNED}


class BM25:
    """Document side (computed once):  idf(t) * tf(t,d)(k1+1) / (tf(t,d) + k1(1 - b + b |d|/avg|d|)),
    idf(t) = log(1 + (N - df + .5) / (df + .5)).
    Query side:  weight(t) = (1 + log tf_q(t)) * idf(t)^idf_pow    (log_tf=False: the raw count tf_q; idf_pow=0: no extra idf)
    score(q, d) = sum over the query terms of  weight(t) * (document side)."""

    def __init__(self, docs, k1=2.0, b=0.75, stop=True, log_tf=True, idf_pow=0.0):      # defaults = the TUNED setting
        self.log_tf, self.idf_pow = log_tf, idf_pow
        self.vec = CountVectorizer(analyzer=lambda text: tokenize(text, stop), dtype=np.float32)
        tf = self.vec.fit_transform(docs).tocsr()                       # docs x vocab term counts
        n = tf.shape[0]
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        self.idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
        doc_len = np.asarray(tf.sum(axis=1)).ravel().astype(np.float32)
        row = np.repeat(np.arange(n), np.diff(tf.indptr))               # document of every stored entry
        norm = k1 * (1.0 - b + b * doc_len[row] / doc_len.mean())
        data = tf.data * (k1 + 1.0) / (tf.data + norm) * self.idf[tf.indices]
        self.weights = sparse.csr_matrix((data, tf.indices, tf.indptr), shape=tf.shape).T.tocsr()   # vocab x docs

    def scores(self, texts, log_tf=None, idf_pow=None):
        """Dense (len(texts), n_docs) score matrix (log_tf / idf_pow default to the values given at construction)."""
        log_tf = self.log_tf if log_tf is None else log_tf
        idf_pow = self.idf_pow if idf_pow is None else idf_pow
        q = self.vec.transform(texts).tocsr()
        if log_tf:
            q.data = 1.0 + np.log(q.data)
        if idf_pow:
            q.data = q.data * self.idf[q.indices] ** idf_pow
        return (q @ self.weights).toarray()

    def search(self, texts, k, chunk=500):
        """Top-k item indices per text, best first (scored chunk by chunk to bound memory)."""
        return np.vstack([topk_indices(self.scores(texts[s: s + chunk]), k) for s in range(0, len(texts), chunk)])
