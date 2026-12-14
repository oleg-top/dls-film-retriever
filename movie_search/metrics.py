import math

import numpy as np
import pandas as pd

from .data import SEED, TOP_K


def dcg(grades):
    return sum((2 ** g - 1) / math.log2(rank + 1) for rank, g in enumerate(grades, 1))


def query_metrics(ranking, rels):
    ranking = ranking[:TOP_K]
    if len(set(ranking)) != len(ranking):
        raise ValueError("Repeated document in a ranking")
    ideal = dcg(sorted(rels.values(), reverse=True)[:10])
    grades = [rels.get(doc, 0) for doc in ranking]
    ranks = [r for r, g in enumerate(grades, 1) if g > 0]
    positives = sum(g > 0 for g in rels.values())
    ap = sum(i / r for i, r in enumerate(ranks, 1))
    return {
        "nDCG@10": dcg(grades[:10]) / ideal if ideal else 0.0,
        "AP@100": ap / positives if positives else 0.0,
        "RR@100": 1 / ranks[0] if ranks else 0.0,
        "Recall@100": len(ranks) / positives if positives else 0.0,
    }


def evaluate(runs, qrels):
    rows = []
    for system, rankings in runs.items():
        if set(rankings) != set(qrels):
            raise ValueError(f"{system}: query IDs differ from qrels")
        for qid, rels in qrels.items():
            rows.append(dict(system=system, qid=qid, **query_metrics(rankings[qid], rels)))
    per_query = pd.DataFrame(rows).set_index(["system", "qid"])
    means = per_query.groupby(level="system", sort=False).mean().rename(
        columns={"AP@100": "MAP@100", "RR@100": "MRR@100"})
    return means, per_query


def paired_randomization(deltas, trials=20000):
    delta = np.asarray(deltas, dtype=float)
    signs = np.random.default_rng(SEED).choice([-1, 1], size=(trials, len(delta)))
    observed = abs(delta.mean())
    count = (np.abs((signs * delta).mean(axis=1)) >= observed - 1e-14).sum()
    return (1 + int(count)) / (1 + trials)
