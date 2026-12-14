from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from .data import SEED, TOP_K


def squared_l2(x, q):
    delta = x - q
    return np.einsum("ij,ij->i", delta, delta)


def closest(ids, distances, k):
    return ids[np.lexsort((ids, distances))[:k]].tolist()


def exact_search(vectors, query, k=TOP_K):
    return closest(np.arange(len(vectors)), squared_l2(vectors, query), k)


def fit_centers(sample, count):
    model = KMeans(n_clusters=count, random_state=SEED, n_init=1, max_iter=40, algorithm="lloyd")
    return model.fit(sample).cluster_centers_.astype(np.float32)


def assign(vectors, centers):
    center_norms = np.einsum("ij,ij->i", centers, centers)
    assigned = np.empty(len(vectors), dtype=np.int32)
    for start in range(0, len(vectors), 512):
        block = vectors[start:start + 512]
        distances = center_norms - 2 * (block @ centers.T)
        assigned[start:start + len(block)] = distances.argmin(axis=1)
    return assigned


@dataclass
class ANNIndex:
    centers: np.ndarray
    offsets: np.ndarray
    postings: np.ndarray
    books: np.ndarray
    codes: np.ndarray

    @classmethod
    def build(cls, vectors, nlist=64, m=24, levels=256, train_size=6144):
        n, dim = vectors.shape
        if dim % m or not 1 <= levels <= 256 or min(n, train_size) < max(nlist, levels):
            raise ValueError("Check dimensionality, training sample, nlist and PQ code size.")
        rng = np.random.default_rng(SEED)
        sample = vectors[rng.permutation(n)[:train_size]]
        centers = fit_centers(sample, nlist)
        cells = assign(vectors, centers)
        postings = np.argsort(cells, kind="stable").astype(np.int32)
        offsets = np.r_[0, np.bincount(cells, minlength=nlist).cumsum()].astype(np.int32)
        blocks = vectors.reshape(n, m, dim // m)
        training = sample.reshape(len(sample), m, dim // m)
        books, codes = [], np.empty((n, m), dtype=np.uint8)
        for j in range(m):
            book = fit_centers(np.ascontiguousarray(training[:, j]), levels)
            codes[:, j] = assign(blocks[:, j], book)
            books.append(book)
        return cls(centers, offsets, postings, np.stack(books), codes)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            np.savez(stream, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(**dict(data))

    def search(self, mode, query, k=TOP_K, nprobe=8, vectors=None):
        if mode not in ("IVF", "PQ", "IVF-PQ"):
            raise ValueError(f"Unknown index: {mode}")
        if mode == "PQ":
            ids = np.arange(len(self.codes), dtype=np.int32)
        else:
            if not 1 <= nprobe <= len(self.centers):
                raise ValueError("nprobe must be between 1 and nlist")
            cells = np.argsort(squared_l2(self.centers, query), kind="stable")[:nprobe]
            ids = np.concatenate([self.postings[self.offsets[i]:self.offsets[i + 1]] for i in cells])
        if mode == "IVF":
            if vectors is None:
                raise ValueError("IVF requires the original vectors")
            distances = squared_l2(vectors[ids], query)
        else:
            m, _, width = self.books.shape
            table = ((self.books - query.reshape(m, 1, width)) ** 2).sum(axis=2)
            codes = self.codes if mode == "PQ" else self.codes[ids]
            distances = table[np.arange(m), codes].sum(axis=1)
        return closest(ids, distances, k), len(ids)

    def storage_bytes(self, vector_bytes):
        ivf = self.centers.nbytes + self.postings.nbytes + self.offsets.nbytes
        pq = self.codes.nbytes + self.books.nbytes
        return {"Exact": vector_bytes, "IVF": vector_bytes + ivf, "PQ": pq, "IVF-PQ": ivf + pq}
