"""Two-stage BM25 retrieval: pages first, then sentences inside the top pages.

Written with scipy sparse matrices instead of an external BM25 package so the
whole pipeline has no Java or Lucene dependency.
"""
import os
import pickle
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from .corpus import title_text

STOP = set("""a an the of in on at to for from by with and or is are was were be been
being as that this these those it its he she they his her their has have had do does
did not no only also into than then there which who whom what when where while""".split())

_tok_re = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return [t for t in _tok_re.findall(text.lower()) if t not in STOP]


class BM25:
    def __init__(self, k1=0.9, b=0.4):
        self.k1, self.b = k1, b

    def fit(self, docs):
        self.vec = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        tf = self.vec.fit_transform(docs).tocsr().astype(np.float32)
        n = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * dl / max(dl.mean(), 1e-9))
        tf = tf.tocoo()
        w = tf.data * (self.k1 + 1) / (tf.data + norm[tf.row]) * idf[tf.col]
        self.W = sparse.csc_matrix((w, (tf.row, tf.col)), shape=tf.shape)
        return self

    def scores(self, query):
        ids = [self.vec.vocabulary_[t] for t in set(tokenize(query)) if t in self.vec.vocabulary_]
        if not ids:
            return np.zeros(self.W.shape[0], dtype=np.float32)
        return np.asarray(self.W[:, ids].sum(1)).ravel()


def _norm_title(t):
    t = re.sub(r"\s*\(.*?\)\s*", " ", title_text(t))
    return " ".join(tokenize_keep(t))


def tokenize_keep(text):
    return _tok_re.findall(text.lower())


class Retriever:
    """retrieve(claim, k) -> list of {"id","page","text"} sentences."""

    def __init__(self, sents, pages, n_pages=5):
        self.sents, self.pages, self.n_pages = sents, pages, n_pages
        self.page_ids = list(pages.keys())
        page_docs = []
        for pid in self.page_ids:
            title = title_text(pid)
            body = " ".join(s["text"] for s in pages[pid][:8])
            page_docs.append(f"{title} {title} {body}")
        self.page_bm25 = BM25().fit(page_docs)
        self.sent_bm25 = BM25().fit([f"{title_text(s['page'])} {s['text']}" for s in sents])
        self.sent_index = {s["id"]: i for i, s in enumerate(sents)}
        self.page_rows = {}
        for i, s in enumerate(sents):
            self.page_rows.setdefault(s["page"], []).append(i)
        self.title_map = {}
        for pid in self.page_ids:
            key = _norm_title(pid)
            if key:
                self.title_map.setdefault(key, []).append(pid)

    def title_matches(self, claim):
        toks = tokenize_keep(claim)
        found = []
        for n in range(min(6, len(toks)), 0, -1):
            for i in range(len(toks) - n + 1):
                key = " ".join(toks[i:i + n])
                if n == 1 and key in STOP:
                    continue
                for pid in self.title_map.get(key, []):
                    if pid not in found:
                        found.append(pid)
        return found[:5]

    def candidate_pages(self, claim):
        sc = self.page_bm25.scores(claim)
        top = np.argsort(-sc)[: self.n_pages]
        pages = self.title_matches(claim)
        for i in top:
            if sc[i] > 0 and self.page_ids[i] not in pages:
                pages.append(self.page_ids[i])
        return pages[: self.n_pages + 3]

    def retrieve(self, claim, k=5):
        pages = self.candidate_pages(claim)
        rows = [r for p in pages for r in self.page_rows.get(p, [])]
        if not rows:
            return []
        sc = self.sent_bm25.scores(claim)[rows]
        order = np.argsort(-sc)[:k]
        return [{"id": self.sents[rows[j]]["id"], "page": self.sents[rows[j]]["page"],
                 "text": self.sents[rows[j]]["text"], "score": float(sc[j])} for j in order]

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
