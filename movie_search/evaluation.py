from time import perf_counter

import numpy as np
import pandas as pd

from .ann import exact_search
from .data import TOP_K


def benchmark_ann(vectors, queries, index, probes=(1, 4, 8, 16)):
    sizes = index.storage_bytes(vectors.nbytes)
    runs, records = {}, []
    modes = [("Exact", 0), ("PQ", 0)] + [(m, p) for m in ("IVF", "IVF-PQ") for p in probes]
    for mode, probe in modes:
        name = f"{mode} p={probe}" if probe else mode
        rankings, stats = {}, []
        for qid, query in queries.items():
            start = perf_counter()
            if mode == "Exact":
                ids, work = exact_search(vectors, query), len(vectors)
            else:
                ids, work = index.search(mode, query, nprobe=probe, vectors=vectors)
            ms = (perf_counter() - start) * 1000
            rankings[qid] = ids
            truth = ids if mode == "Exact" else runs["Exact"][qid]
            recall = [len(set(ids[:k]).intersection(truth[:k])) / len(truth[:k]) for k in (10, TOP_K)]
            stats.append([*recall, work, ms])
        runs[name] = rankings
        values = np.asarray(stats)
        records.append({"system": name, "mode": mode, "nprobe": probe or None,
                        "NN-recall@10": values[:, 0].mean(),
                        "NN-recall@100": values[:, 1].mean(), "docs_scored": values[:, 2].mean(),
                        "centroids": len(index.centers) if probe else 0,
                        "ADC_table_entries": index.books.shape[0] * index.books.shape[1] if "PQ" in mode else 0,
                        "index_MiB": sizes[mode] / 2**20, "median_ms": np.median(values[:, 3])})
    return runs, pd.DataFrame(records).set_index("system")
