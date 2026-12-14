from collections import defaultdict

from .data import TOP_K

FIELD_WEIGHTS = dict(title=.20, cast=.11, director=.08, genre=.04, year=.03, origin=.04, plot=.50)


def ranked(scores, k=TOP_K):
    return sorted(scores, key=lambda doc: (-scores[doc], doc))[:k]


def rrf(rankings, k=TOP_K, constant=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] += 1 / (constant + rank)
    return ranked(scores, k)


def weighted_sum(by_field, weights, k=TOP_K):
    scores = defaultdict(float)
    for field, values in by_field.items():
        if not values:
            continue
        maximum = max(values.values())
        for doc, value in values.items():
            scores[doc] += weights[field] * (value / maximum)
    return ranked(scores, k)


def field_candidates(indexes, query, k=TOP_K):
    by_field = {name: index.search(query, k) for name, index in indexes.items()}
    return {
        "BM25 fields RRF": rrf(by_field.values(), k),
        "BM25 fields weighted": weighted_sum(by_field, FIELD_WEIGHTS, k),
    }
