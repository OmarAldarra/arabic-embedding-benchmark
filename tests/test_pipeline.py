"""End to end: run the benchmark on the local synthetic tasks with a fake model (no downloads),
then check the results files, the schema, the report, and that MTEB's scores match our own metric code."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from arbench.controllers import EvaluationController, ReportController
from arbench.helpers.config import load_config, read_yaml
from arbench.helpers.metrics import evaluate
from arbench.stores.tasks import TaskProviderFactory
from arbench.stores.tasks.providers.LocalBEIRTaskProvider import read_beir, reviewed_query_ids
from tests.fakes import HashEncoder, fake_load_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "synthetic_wikipedia_ar"


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    cfg = load_config(ROOT / "configs" / "benchmark.yaml", [
        f"output_dir={out}", "run.device=cpu", "run.show_progress_bar=false", "run.raise_error=true",
        f"efficiency.texts={DATA}", "efficiency.n_queries=20", "efficiency.n_documents=64", "efficiency.warmup=1",
    ])
    tasks_cfg = read_yaml(ROOT / "configs" / "tasks.yaml")
    for entry in tasks_cfg["suites"]["synthetic"]["tasks"]:   # make paths independent of the working directory
        entry["local_beir"] = str(DATA)
        if "review_csv" in entry:
            entry["review_csv"] = str(DATA / "human_review_eval_60.csv")
    specs = TaskProviderFactory().build_tasks(tasks_cfg, ["synthetic"])
    models = [{"name": "fake-a", "model": "fake/a"}, {"name": "fake-b", "model": "fake/b", "batch_size": 8}]
    records = EvaluationController(cfg, load_model=fake_load_model).run_benchmark(models, specs)
    ReportController(cfg, tasks_cfg, ["synthetic"]).write()
    return out, records


def test_files_written(run_dir):
    out, records = run_dir
    assert len(records) == 2
    for name in ("fake-a", "fake-b"):
        assert (out / name / "results.json").exists()
        with open(out / name / "scores.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert {"ndcg_at_10", "recall_at_1", "mrr_at_10", "map_at_100"} <= {r["metric"] for r in rows}
    for name in ("leaderboard.md", "summary.csv", "scores_all.csv", "config_used.yaml"):
        assert (out / name).exists()


def test_results_match_schema(run_dir):
    import jsonschema

    out, _ = run_dir
    schema = json.loads((ROOT / "schemas" / "results.schema.json").read_text(encoding="utf-8"))
    for name in ("fake-a", "fake-b"):
        jsonschema.validate(json.loads((out / name / "results.json").read_text(encoding="utf-8")), schema)


def test_every_task_and_split_scored(run_dir):
    _, records = run_dir
    rows = records[0]["tasks"]
    got = {(r["task"], r["split"]) for r in rows}
    assert got == {(t, s) for t in ("SyntheticWikiArRetrieval", "SyntheticWikiArReviewedRetrieval")
                   for s in ("dev", "test")}
    assert not records[0]["errors"]
    eff = records[0]["efficiency"]
    assert eff["embedding_dim"] == 128 and eff["query_latency_ms_p95"] >= eff["query_latency_ms_p50"] > 0


def own_scores(split: str, keep=None) -> dict:
    """Score the fake model with arbench.metrics, independently of MTEB."""
    corpus, queries, qrels = read_beir(DATA, split, keep)
    enc = HashEncoder()
    doc_ids = [d["_id"] for d in corpus]
    docs = np.stack([enc.vector((d.get("title", "") + " " + d["text"]).strip()) for d in corpus])
    run = {}
    for qid, q in queries.items():
        scores = docs @ enc.vector(q["text"])
        top = np.argsort(-scores)[:100]
        run[qid] = {doc_ids[i]: float(scores[i]) for i in top}
    return evaluate(qrels, run, ks=(1, 10, 100))


@pytest.mark.parametrize("split", ["dev", "test"])
def test_mteb_scores_match_our_metrics(run_dir, split):
    _, records = run_dir
    row = next(r for r in records[0]["tasks"] if r["task"] == "SyntheticWikiArRetrieval" and r["split"] == split)
    ours = own_scores(split)
    for metric in ("ndcg_at_10", "recall_at_10", "mrr_at_10", "map_at_100", "recall_at_1"):
        assert row["metrics"][metric] == pytest.approx(ours[metric], abs=2e-3), metric


def test_reviewed_subset_is_smaller(run_dir):
    _, records = run_dir
    keep = reviewed_query_ids(DATA / "human_review_eval_60.csv")
    _, queries, _ = read_beir(DATA, "test", keep)
    assert 0 < len(queries) < 137
    row = next(r for r in records[0]["tasks"] if r["task"] == "SyntheticWikiArReviewedRetrieval" and r["split"] == "test")
    assert row["metrics"]["ndcg_at_10"] == pytest.approx(own_scores("test", keep)["ndcg_at_10"], abs=2e-3)


def test_leaderboard_has_both_models(run_dir):
    out, _ = run_dir
    text = (out / "leaderboard.md").read_text(encoding="utf-8")
    assert "fake-a" in text and "fake-b" in text
