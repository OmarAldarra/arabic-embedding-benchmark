"""Our metric code must agree with two independent libraries (ranx and pytrec_eval)."""
import random

import pytest

from arbench.helpers.metrics import evaluate, query_metrics, ranked


def random_case(seed: int, n_queries=30, n_docs=60):
    rng = random.Random(seed)
    qrels, run = {}, {}
    for q in range(n_queries):
        positives = rng.sample(range(n_docs), rng.randint(1, 4))
        qrels[f"q{q}"] = {f"d{d}": rng.choice([1, 2]) for d in positives}
        run[f"q{q}"] = {f"d{d}": rng.random() for d in rng.sample(range(n_docs), 40)}
    return qrels, run


def test_hand_example():
    # The only relevant document is ranked 2nd.
    m = query_metrics({"a": 1}, ["b", "a", "c"], k=10)
    assert m["recall"] == 1.0
    assert m["mrr"] == 0.5
    assert m["hit_rate"] == 1.0
    assert m["map"] == 0.5
    assert m["ndcg"] == pytest.approx(1 / 1.5849625007211562)  # 1 / log2(3)
    assert query_metrics({"a": 1}, ["b", "a", "c"], k=1)["recall"] == 0.0


def test_ties_are_broken_by_document_id():
    assert ranked({"b": 1.0, "a": 1.0, "c": 2.0}) == ["c", "a", "b"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_pytrec_eval(seed):
    import pytrec_eval

    qrels, run = random_case(seed)
    measures = {"ndcg_cut.10", "recall.10", "map_cut.100", "recip_rank"}
    per_query = pytrec_eval.RelevanceEvaluator(qrels, measures).evaluate(run)
    ref = {key: sum(q[key] for q in per_query.values()) / len(per_query)
           for key in ("ndcg_cut_10", "recall_10", "map_cut_100")}
    ours = evaluate(qrels, run, ks=(10, 100))
    assert ours["ndcg_at_10"] == pytest.approx(ref["ndcg_cut_10"], abs=1e-6)
    assert ours["recall_at_10"] == pytest.approx(ref["recall_10"], abs=1e-6)
    assert ours["map_at_100"] == pytest.approx(ref["map_cut_100"], abs=1e-6)


@pytest.mark.parametrize("seed", [3, 4])
def test_matches_ranx(seed):
    from ranx import Qrels, Run
    from ranx import evaluate as ranx_evaluate

    qrels, run = random_case(seed)
    ref = ranx_evaluate(Qrels(qrels), Run(run), ["ndcg@10", "mrr@10", "recall@5", "hit_rate@5", "precision@5"])
    ours = evaluate(qrels, run, ks=(5, 10))
    # ranx's ndcg uses the same linear gain (rel / log2(rank + 1)) as MTEB and pytrec_eval
    assert ours["ndcg_at_10"] == pytest.approx(ref["ndcg@10"], abs=1e-6)
    assert ours["mrr_at_10"] == pytest.approx(ref["mrr@10"], abs=1e-6)
    assert ours["recall_at_5"] == pytest.approx(ref["recall@5"], abs=1e-6)
    assert ours["hit_rate_at_5"] == pytest.approx(ref["hit_rate@5"], abs=1e-6)
    assert ours["precision_at_5"] == pytest.approx(ref["precision@5"], abs=1e-6)
