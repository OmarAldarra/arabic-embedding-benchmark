from datasets import Dataset

from arbench.stores.tasks.subsample import subsample_split


def split_data(top_ranked=None):
    corpus = Dataset.from_list([{"id": f"d{i}", "title": "", "text": f"passage {i}"} for i in range(100)])
    queries = Dataset.from_list([{"id": f"q{i}", "text": f"query {i}"} for i in range(20)])
    qrels = {f"q{i}": {f"d{i}": 1, f"d{i + 50}": 0} for i in range(20)}
    return {"corpus": corpus, "queries": queries, "relevant_docs": qrels, "top_ranked": top_ranked}


def test_retrieval_keeps_judged_passages_and_fills_to_max_corpus():
    small = subsample_split(split_data(), max_queries=5, max_corpus=30, seed=1)
    chosen = set(small["queries"]["id"])
    assert len(chosen) == 5 and set(small["relevant_docs"]) == chosen
    kept = set(small["corpus"]["id"])
    assert len(kept) == 30
    for q in chosen:
        assert set(small["relevant_docs"][q]) <= kept   # every judged passage stays


def test_same_seed_same_subsample():
    a = subsample_split(split_data(), 5, 30, seed=7)
    b = subsample_split(split_data(), 5, 30, seed=7)
    assert a["queries"]["id"] == b["queries"]["id"] and a["corpus"]["id"] == b["corpus"]["id"]


def test_reranking_keeps_the_candidates_of_the_chosen_queries():
    top = {f"q{i}": [f"d{i}", f"d{i + 50}", f"d{(i + 7) % 100}"] for i in range(20)}
    small = subsample_split(split_data(top), max_queries=4, max_corpus=None, seed=3)
    chosen = set(small["queries"]["id"])
    assert set(small["top_ranked"]) == chosen
    assert set(small["corpus"]["id"]) == {d for q in chosen for d in top[q]}


def test_no_limits_keeps_everything():
    small = subsample_split(split_data(), None, None, seed=1)
    assert len(small["queries"]) == 20 and len(small["corpus"]) == 100
