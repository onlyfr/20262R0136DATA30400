"""Okapi BM25 over the item texts."""
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from src.common import topk_indices

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Lower-case alphanumeric tokens; nothing is removed or stemmed."""
    return _TOKEN.findall(text.lower())


def query_text(reviews):
    """A query is its (non-empty) reviews written one after another."""
    return " ".join(r for r in reviews if r)


class BM25:
    """score(q, d) = sum over query tokens t of  tf_q(t) * idf(t) * tf(t,d)(k1+1) / (tf(t,d) + k1(1 - b + b |d|/avg|d|))
    idf(t) = log(1 + (N - df + .5) / (df + .5)).   tf_q is the raw count of t in the query."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.vec = CountVectorizer(analyzer=tokenize, dtype=np.float32)
        tf = self.vec.fit_transform(docs).tocsr()                       # docs x vocab term counts
        n = tf.shape[0]
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
        doc_len = np.asarray(tf.sum(axis=1)).ravel().astype(np.float32)
        row = np.repeat(np.arange(n), np.diff(tf.indptr))               # document of every stored entry
        norm = k1 * (1.0 - b + b * doc_len[row] / doc_len.mean())
        data = tf.data * (k1 + 1.0) / (tf.data + norm) * idf[tf.indices]
        self.weights = sparse.csr_matrix((data, tf.indices, tf.indptr), shape=tf.shape).T.tocsr()   # vocab x docs

    def scores(self, texts):
        """Dense (len(texts), n_docs) score matrix."""
        return (self.vec.transform(texts) @ self.weights).toarray()

    def search(self, texts, k, chunk=500):
        """Top-k item indices per text, best first (scored chunk by chunk to bound memory)."""
        return np.vstack([topk_indices(self.scores(texts[s: s + chunk]), k) for s in range(0, len(texts), chunk)])
