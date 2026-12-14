import math
import re
from collections import Counter, defaultdict

import numpy as np

from .data import TOP_K


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, documents, k1=1.5, b=0.75):
        postings, lengths = defaultdict(dict), []
        for doc, text in enumerate(documents):
            tokens = tokenize(text)
            lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                postings[term][doc] = tf
        n = len(lengths)
        self.n_docs = n
        avgdl = sum(lengths) / max(1, n)
        norm = k1 * (1 - b + b * np.asarray(lengths) / (avgdl or 1))
        self.index = {}
        while postings:
            term, counts = postings.popitem()
            ids = np.fromiter(counts.keys(), dtype=np.int32)
            tf = np.fromiter(counts.values(), dtype=np.float64)
            idf = math.log1p((n - len(ids) + 0.5) / (len(ids) + 0.5))
            self.index[term] = ids, idf * tf * (k1 + 1) / (tf + norm[ids])

    def search(self, query, k=TOP_K):
        scores = np.zeros(self.n_docs)
        for term, qtf in Counter(tokenize(query)).items():
            if term in self.index:
                ids, weights = self.index[term]
                scores[ids] += qtf * weights
        ids = np.flatnonzero(scores > 0)
        top = ids[np.argsort(-scores[ids], kind="stable")[:k]]
        return dict(zip(top.tolist(), scores[top].tolist()))
