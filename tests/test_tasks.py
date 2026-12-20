"""Task loading: suites, shared tasks, the local synthetic set and the reviewed subset."""
from pathlib import Path

import pytest

from arbench.stores.tasks import TaskProviderFactory
from arbench.stores.tasks.providers.LocalBEIRTaskProvider import folder_hash, read_beir, reviewed_query_ids

build_tasks = TaskProviderFactory().build_tasks
unique_tasks = TaskProviderFactory.unique_tasks

DATA = Path(__file__).resolve().parent.parent / "data" / "synthetic_wikipedia_ar"


def test_synthetic_set_is_consistent():
    for split, n in (("dev", 112), ("test", 137)):
        corpus, queries, qrels = read_beir(DATA, split)
        ids = {d["_id"] for d in corpus}
        assert len(queries) == n
        assert all(doc in ids for rel in qrels.values() for doc in rel)


def test_reviewed_ids_need_every_criterion(tmp_path):
    csv = tmp_path / "r.csv"
    csv.write_text("query_id,answerable,natural,type_ok\nq1,1,1,1\nq2,1,0,1\nq3,1,1,\n", encoding="utf-8")
    assert reviewed_query_ids(csv) == {"q1"}


def test_folder_hash_changes_with_content(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    before = folder_hash(tmp_path)
    (tmp_path / "a.txt").write_text("y")
    assert folder_hash(tmp_path) != before


def local_cfg(*suites):
    entry = {"name": "Local", "local_beir": str(DATA), "splits": ["test"]}
    return {"suites": {s: {"weight": 1, "main_metric": "ndcg_at_10", "tasks": [dict(entry)]} for s in suites}}


def test_local_task_loads():
    specs = build_tasks(local_cfg("one"))
    assert [s.source for s in specs] == ["local"]
    task = specs[0].task
    task.load_data()
    split = task.dataset["default"]["test"]
    assert len(split["queries"]) == 137 and len(split["corpus"]) == 691


def test_same_local_name_twice_is_refused():
    with pytest.raises(SystemExit):
        build_tasks(local_cfg("one", "two"))


def test_shared_mteb_task_is_loaded_once_with_union_of_subsets():
    cfg = {"suites": {
        "ar": {"main_metric": "ndcg_at_10", "tasks": [{"name": "MLQARetrieval", "subsets": ["ara-ara"], "splits": ["test"]}]},
        "en": {"main_metric": "ndcg_at_10", "tasks": [{"name": "MLQARetrieval", "subsets": ["eng-eng"], "splits": ["test"]}]},
    }}
    specs = build_tasks(cfg)
    assert len(specs) == 2 and len(unique_tasks(specs)) == 1
    assert set(unique_tasks(specs)[0].hf_subsets) == {"ara-ara", "eng-eng"}
    assert [s.subsets for s in specs] == [["ara-ara"], ["eng-eng"]]
