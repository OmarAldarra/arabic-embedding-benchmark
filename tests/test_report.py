"""Final score, Borda points, ranks and the validation comparison, on hand-made results."""
import pytest

from arbench.controllers import ReportController, ValidationController

TASKS_CFG = {"suites": {
    "retrieval": {"weight": 0.6, "main_metric": "ndcg_at_10", "tasks": [{"name": "A"}, {"name": "B"}]},
    "sts": {"weight": 0.4, "main_metric": "cosine_spearman", "tasks": [{"name": "C"}]},
    "extra": {"weight": 0, "main_metric": "ndcg_at_10", "tasks": [{"name": "D"}]},
}}


def row(suite, task, score, subset="default", split="test", task_type="Retrieval"):
    return {"suite": suite, "task": task, "task_type": task_type, "source": "mteb", "subset": subset, "split": split,
            "main_metric": "x", "main_score": score, "metrics": {"ndcg_at_10": score, "recall_at_1": score / 2}}


def record(name, rows):
    return {"model": {"name": name}, "tasks": rows, "errors": [], "efficiency": None, "not_zero_shot_on": [],
            "run": {"environment": {"device": "cpu"}}}


def report(suites):
    return ReportController({"output_dir": "unused"}, TASKS_CFG, suites)


GOOD = record("good", [row("retrieval", "A", 0.8, split="dev"), row("retrieval", "A", 0.6),
                       row("retrieval", "B", 0.5), row("sts", "C", 0.9, task_type="STS")])
BAD = record("bad", [row("retrieval", "A", 0.2), row("retrieval", "B", 0.1), row("sts", "C", 0.5, task_type="STS")])
PARTIAL = record("partial", [row("retrieval", "A", 0.9), row("sts", "C", 0.9, task_type="STS")])


def test_final_score_is_weighted_mean_of_suites():
    # task A = mean of its splits (0.7); retrieval = (0.7 + 0.5) / 2 = 0.6; final = 0.6*0.6 + 0.4*0.9
    assert report(["retrieval", "sts"]).final_score(GOOD) == pytest.approx(0.6 * 0.6 + 0.4 * 0.9)
    # only the selected suites count, weights divided by their sum
    assert report(["sts"]).final_score(GOOD) == pytest.approx(0.9)
    # a suite with weight 0 is reported but never needed for the final score
    assert report(["retrieval", "sts", "extra"]).final_score(GOOD) == pytest.approx(0.6 * 0.6 + 0.4 * 0.9)


def test_missing_task_means_no_final_score():
    assert report(["retrieval", "sts"]).final_score(PARTIAL) is None


def test_borda_counts_models_beaten_per_task():
    points = ReportController.borda([GOOD, BAD, PARTIAL])
    # A: partial 0.9 > good 0.7 > bad 0.2; B: good > bad; C: good = partial > bad
    assert points == {"partial": 2 + 0 + 1, "good": 1 + 1 + 1, "bad": 0}


def test_ties_share_a_rank():
    assert ReportController.competition_ranks([(1,), (1,), (2,)]) == [1, 1, 3]


def test_leaderboard_order_and_incomplete():
    markdown, summary = report(["retrieval", "sts"]).build([BAD, PARTIAL, GOOD])
    assert [r["model"] for r in summary] == ["good", "bad", "partial"]
    assert "| 3 | partial | incomplete |" in markdown
    assert "Retrieval metrics, mean over the retrieval tasks" in markdown
    assert "mean over the sts tasks" not in markdown   # STS rows have no retrieval metrics


def test_validation_compare():
    published = [
        {"model": "good", "task": "A", "subset": "default", "split": "test", "metric": "ndcg_at_10", "score": 0.605},
        {"model": "good", "task": "B", "subset": "default", "split": "test", "metric": "ndcg_at_10", "score": 0.52},
        {"model": "good", "task": "Z", "subset": "default", "split": "test", "metric": "ndcg_at_10", "score": 0.5},
    ]
    validation = ValidationController({"validation": {"published": published, "tolerance": 0.01}})
    rows = validation.compare([GOOD])
    assert [r["ok"] for r in rows] == [True, False, False]
    assert rows[0]["difference"] == pytest.approx(-0.005)
    assert rows[2]["measured"] is None
    text = validation.to_markdown(rows, None)
    assert "Passed 1 of 3" in text and "missing" in text


def test_model_used_to_build_a_task_is_flagged():
    from arbench.controllers import EvaluationController
    from arbench.models import TaskSpec

    overlap_flags = EvaluationController.overlap_flags

    specs = [TaskSpec("s", "Synth", "ndcg_at_10", None, notes={"selected_with": "org/filter-model"}),
             TaskSpec("s", "MIRACLRetrieval", "ndcg_at_10", None)]
    assert overlap_flags({"model": "org/filter-model"}, specs) == ["Synth (used to build it)"]
    assert overlap_flags({"model": "other", "training_datasets": ["MIRACLRetrieval"]}, specs) == ["MIRACLRetrieval"]


def test_task_in_two_suites_keeps_both_scores():
    cfg = {"suites": {
        "arabic": {"weight": 0.5, "main_metric": "ndcg_at_10", "tasks": [{"name": "MLQA"}]},
        "english": {"weight": 0.5, "main_metric": "ndcg_at_10", "tasks": [{"name": "MLQA"}]},
    }}
    rec = record("m", [row("arabic", "MLQA", 0.72, subset="ara-ara"), row("english", "MLQA", 0.86, subset="eng-eng")])
    markdown, summary = ReportController({"output_dir": "unused"}, cfg, ["arabic", "english"]).build([rec])
    assert summary[0]["task:arabic/MLQA"] == pytest.approx(0.72)
    assert summary[0]["task:english/MLQA"] == pytest.approx(0.86)
    assert "| MLQA, arabic (ndcg_at_10) | MLQA, english (ndcg_at_10) |" in markdown
    assert "72.00" in markdown and "86.00" in markdown
