"""Score products with BM25 using raw or log-scaled query term frequencies."""
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from src.common import topk_indices

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text, stop=True):
    """Extract lowercase alphanumeric tokens and optionally remove English stop words."""
    tokens = _TOKEN.findall(text.lower())
    return [t for t in tokens if t not in ENGLISH_STOP_WORDS] if stop else tokens


def query_text(reviews):
    """Join nonempty reviews into a single query."""
    return " ".join(r for r in reviews if r)


BASIC = dict(k1=1.5, stop=False, log_tf=False, idf_pow=0.0)
TUNED = dict(k1=2.0, stop=True, log_tf=True, idf_pow=0.0)
PRESETS = {"basic": BASIC, "tuned": TUNED}


class BM25:
    """Precompute BM25 document weights in a sparse term-by-product matrix.
    Query weights use raw counts or 1 + log(count), optionally scaled by an IDF power."""

    def __init__(self, docs, k1=2.0, b=0.75, stop=True, log_tf=True, idf_pow=0.0):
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
        """Return one row of catalog scores per query."""
        log_tf = self.log_tf if log_tf is None else log_tf
        idf_pow = self.idf_pow if idf_pow is None else idf_pow
        q = self.vec.transform(texts).tocsr()
        if log_tf:
            q.data = 1.0 + np.log(q.data)
        if idf_pow:
            q.data = q.data * self.idf[q.indices] ** idf_pow
        return (q @ self.weights).toarray()

    def search(self, texts, k, chunk=500):
        """Score queries in batches and return the top k product indices per query."""
        return np.vstack([topk_indices(self.scores(texts[s: s + chunk]), k) for s in range(0, len(texts), chunk)])
