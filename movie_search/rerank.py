from time import perf_counter

from .fusion import ranked
from .neural import CE_LENGTH


def rerank_all(encoder, query, candidates, movies, *, max_length=CE_LENGTH):
    scores = encoder.score(query, candidates, movies, max_length=max_length)
    return ranked(scores, len(candidates))


def compare_lengths(encoder, queries, candidates, movies, names):
    runs = {name: {} for name in names.values()}
    timings = []
    first = next(iter(queries))
    for length in names:
        rerank_all(encoder, queries[first], candidates[first], movies, max_length=length)
    for position, (qid, query) in enumerate(queries.items()):
        ids = candidates[qid]
        for length in (reversed(names) if position % 2 else names):
            name = names[length]
            start = perf_counter()
            ranking = rerank_all(encoder, query, ids, movies, max_length=length)
            elapsed_ms = (perf_counter() - start) * 1000
            if sorted(ranking) != sorted(ids):
                raise ValueError(f"{name} changed the set of candidates for {qid}")
            runs[name][qid] = ranking
            timings.append(dict(system=name, qid=qid, max_length=length, ms=elapsed_ms))
    return runs, timings
