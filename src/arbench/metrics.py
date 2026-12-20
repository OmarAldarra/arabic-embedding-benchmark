"""Reference implementation of the retrieval metrics, with the definitions used in METHODOLOGY.md.

The benchmark takes its scores from MTEB. This module computes the same metrics independently
from a run (ranked results) and the relevance judgments, so the numbers can be checked:
tests compare it with ranx and pytrec_eval, and with MTEB's own scores on the same predictions.

Definitions, for one query with relevant set R and ranked list d1, d2, ... (cut at k):
  recall@k     |relevant in top k| / |R|
  precision@k  |relevant in top k| / k
  hit_rate@k   1 if any relevant document is in the top k, else 0
  mrr@k        1 / rank of the first relevant document in the top k (0 if none)
  map@k        sum of precision@i over the ranks i <= k that hold a relevant document, divided by |R|
  ndcg@k       DCG@k / IDCG@k with linear gain (gain = relevance label) and discount log2(rank + 1)
Each metric is averaged over the queries that have at least one relevant document.
"""
import math

Qrels = dict[str, dict[str, int]]   # query id -> {document id: relevance label}
Run = dict[str, dict[str, float]]   # query id -> {document id: score}


def ranked(scores: dict[str, float]) -> list[str]:
    """Documents by descending score; ties broken by document id so results are deterministic."""
    return [doc for doc, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]


def query_metrics(relevant: dict[str, int], ranking: list[str], k: int) -> dict[str, float]:
    """All metrics at cut-off k for one query."""
    positives = {doc for doc, label in relevant.items() if label > 0}
    top = ranking[:k]
    hits = [doc in positives for doc in top]
    n_hits = sum(hits)
    first = next((i for i, hit in enumerate(hits) if hit), None)

    precisions = []
    found = 0
    for i, hit in enumerate(hits, start=1):
        if hit:
            found += 1
            precisions.append(found / i)

    dcg = sum(relevant.get(doc, 0) / math.log2(i + 1) for i, doc in enumerate(top, start=1) if relevant.get(doc, 0) > 0)
    ideal = sorted((label for label in relevant.values() if label > 0), reverse=True)[:k]
    idcg = sum(label / math.log2(i + 1) for i, label in enumerate(ideal, start=1))

    return {
        "recall": n_hits / len(positives),
        "precision": n_hits / k,
        "hit_rate": float(n_hits > 0),
        "mrr": 0.0 if first is None else 1 / (first + 1),
        "map": sum(precisions) / len(positives),
        "ndcg": dcg / idcg if idcg else 0.0,
    }


def evaluate(qrels: Qrels, run: Run, ks=(1, 5, 10, 100)) -> dict[str, float]:
    """Mean of every metric at every k over the queries with at least one relevant document."""
    totals: dict[str, float] = {}
    n = 0
    for query, relevant in qrels.items():
        if not any(label > 0 for label in relevant.values()):
            continue
        n += 1
        ranking = ranked(run.get(query, {}))
        for k in ks:
            for name, value in query_metrics(relevant, ranking, k).items():
                key = f"{name}_at_{k}"  # same names as MTEB, e.g. ndcg_at_10
                totals[key] = totals.get(key, 0.0) + value
    return {name: value / n for name, value in totals.items()} if n else {}
