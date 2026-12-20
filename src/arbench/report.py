"""Build the results tables and a leaderboard-style summary from results/*/results.json.

Scoring (see METHODOLOGY.md, "Final score"):
  task score   the suite's main metric, averaged over the task's subsets and splits
  suite score  mean of its task scores
  final score  weighted mean of the suite scores, with the weights in configs/tasks.yaml;
               only models with every suite get a final score (others show "incomplete")
  Borda rank   per task, each model gets one point per model it beats; points are summed
Scores are shown x 100.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

RETRIEVAL_COLUMNS = [
    ("recall_at_1", "R@1"), ("recall_at_5", "R@5"), ("recall_at_10", "R@10"), ("hit_rate_at_5", "Hit@5"),
    ("mrr_at_10", "MRR@10"), ("ndcg_at_10", "nDCG@10"), ("map_at_100", "MAP@100"),
]
EFFICIENCY_COLUMNS = [
    ("query_latency_ms_p50", "query p50 ms"), ("query_latency_ms_p95", "query p95 ms"),
    ("doc_batch_latency_ms_p50", "batch p50 ms"), ("doc_batch_latency_ms_p95", "batch p95 ms"),
    ("throughput_docs_per_s", "docs/s"), ("peak_gpu_memory_mb", "GPU MB"), ("size_mb", "size MB"),
    ("n_parameters", "params"), ("embedding_dim", "dim"), ("index_mb_per_1m_docs", "index MB / 1M"),
    ("max_seq_length", "max len"),
]


def load_records(results_dir: str | Path) -> list[dict]:
    records = []
    for path in sorted(Path(results_dir).glob("*/results.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def task_scores(record: dict) -> dict[tuple[str, str], float]:
    """(suite, task) -> main score averaged over subsets and splits."""
    values = defaultdict(list)
    for row in record["tasks"]:
        values[(row["suite"], row["task"])].append(row["main_score"])
    return {key: sum(v) / len(v) for key, v in values.items()}


def suite_scores(record: dict) -> dict[str, float]:
    by_suite = defaultdict(list)
    for (suite, _), score in task_scores(record).items():
        by_suite[suite].append(score)
    return {suite: sum(v) / len(v) for suite, v in by_suite.items()}


def expected_tasks(tasks_cfg: dict, suites: list[str]) -> dict[str, set[str]]:
    return {s: {t["name"] for t in tasks_cfg["suites"][s]["tasks"]} for s in suites}


def final_score(record: dict, tasks_cfg: dict, suites: list[str]) -> float | None:
    """Weighted mean of suite scores; None if any task of a weighted suite is missing."""
    scores = task_scores(record)
    done = defaultdict(set)
    for suite, task in scores:
        done[suite].add(task)
    total, weights = 0.0, 0.0
    suite_values = suite_scores(record)
    for suite, names in expected_tasks(tasks_cfg, suites).items():
        weight = tasks_cfg["suites"][suite].get("weight", 0)
        if not weight:
            continue
        if not names <= done[suite]:
            return None
        total += weight * suite_values[suite]
        weights += weight
    return total / weights if weights else None


def borda(records: list[dict]) -> dict[str, int]:
    points = defaultdict(int)
    per_task = defaultdict(dict)
    for record in records:
        for key, score in task_scores(record).items():
            per_task[key][record["model"]["name"]] = score
    for scores in per_task.values():
        for model, score in scores.items():
            points[model] += sum(score > other for other in scores.values())
    return dict(points)


def retrieval_detail(record: dict, suite: str) -> dict[str, float]:
    """Mean of each retrieval metric over the tasks of one suite (each task weighted equally)."""
    per_task = defaultdict(lambda: defaultdict(list))
    for row in record["tasks"]:
        if row["suite"] == suite:
            for key, _ in RETRIEVAL_COLUMNS:
                if key in row["metrics"]:
                    per_task[row["task"]][key].append(row["metrics"][key])
    out = {}
    for key, _ in RETRIEVAL_COLUMNS:
        values = [sum(m[key]) / len(m[key]) for m in per_task.values() if m.get(key)]
        if values:
            out[key] = sum(values) / len(values)
    return out


def pct(value) -> str:
    return "" if value is None else f"{100 * value:.2f}"


def fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:,.1f}" if value >= 100 else f"{value:.2f}"
    if isinstance(value, int) and value >= 1_000_000:
        return f"{value / 1e6:.0f}M"
    return str(value)


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


def competition_ranks(keys: list[tuple]) -> list[int]:
    """1, 1, 3 style ranks: models with equal keys share a rank."""
    return [1 + sum(other < key for other in keys) for key in keys]


def retrieval_suites(records: list[dict], suites: list[str]) -> list[str]:
    """The selected suites that hold retrieval results."""
    found = {row["suite"] for r in records for row in r["tasks"] if row.get("task_type") == "Retrieval"}
    return [s for s in suites if s in found]


def build(records: list[dict], tasks_cfg: dict, suites: list[str]) -> tuple[str, list[dict]]:
    """Return the leaderboard Markdown and one summary row per model."""
    points = borda(records)
    summary = []
    for record in records:
        name = record["model"]["name"]
        row = {"model": name, "final_score": final_score(record, tasks_cfg, suites), "borda_points": points.get(name, 0),
               **{f"suite:{s}": v for s, v in suite_scores(record).items()},
               **{f"task:{t}": v for (_, t), v in task_scores(record).items()},
               **{f"eff:{k}": v for k, v in (record.get("efficiency") or {}).items()},
               "not_zero_shot_on": ";".join(record.get("not_zero_shot_on") or []),
               "errors": len(record.get("errors") or [])}
        summary.append(row)
    sort_key = lambda r: (r["final_score"] is None, -(r["final_score"] or 0), -r["borda_points"])
    summary.sort(key=sort_key)
    ranks = competition_ranks([sort_key(r) for r in summary])

    weights = {s: tasks_cfg["suites"][s].get("weight", 0) for s in suites}
    lines = ["# Arabic embedding benchmark: results", ""]
    lines += ["Final score = weighted mean of the suite scores (weights: "
              + ", ".join(f"{s} {w:g}" for s, w in weights.items())
              + "; divided by their sum, so only the suites in this report count). Scores x 100. "
              "The final score is a convenience: compare models on the per-suite and per-task tables "
              "(see METHODOLOGY.md).", ""]
    header = ["Rank", "Model", "Final"] + suites + ["Borda", "Not zero-shot on"]
    rows = []
    for rank, row in zip(ranks, summary):
        rows.append([str(rank), row["model"], pct(row["final_score"]) or "incomplete"]
                    + [pct(row.get(f"suite:{s}")) for s in suites]
                    + [str(row["borda_points"]), row["not_zero_shot_on"] or "-"])
    lines += table(header, rows)

    task_names = [(s, t["name"], t.get("main_metric", tasks_cfg["suites"][s]["main_metric"]))
                  for s in suites for t in tasks_cfg["suites"][s]["tasks"]]
    lines += ["", "## Scores per task (main metric)", ""]
    lines += table(["Model"] + [f"{t} ({m})" for _, t, m in task_names],
                   [[r["model"]] + [pct(r.get(f"task:{t}")) for _, t, _ in task_names] for r in summary])

    by_name = {r["model"]["name"]: r for r in records}
    for suite in retrieval_suites(records, suites):
        lines += ["", f"## Retrieval metrics, mean over the {suite} tasks", ""]
        lines += table(["Model"] + [label for _, label in RETRIEVAL_COLUMNS],
                       [[r["model"]] + [pct(retrieval_detail(by_name[r["model"]], suite).get(k))
                                        for k, _ in RETRIEVAL_COLUMNS] for r in summary])

    lines += ["", "## Efficiency", ""]
    eff_rows = []
    for r in summary:
        eff = by_name[r["model"]].get("efficiency") or {}
        env = by_name[r["model"]]["run"]["environment"]
        eff_rows.append([r["model"], env.get("gpu") or env.get("device")] + [fmt(eff.get(k)) for k, _ in EFFICIENCY_COLUMNS])
    lines += table(["Model", "Hardware"] + [label for _, label in EFFICIENCY_COLUMNS], eff_rows)

    problems = [(r["model"]["name"], e) for r in records for e in r.get("errors") or []]
    if problems:
        lines += ["", "## Errors", ""] + [f"- {m}: {e['task']}: {e['error']}" for m, e in problems]
    lines += ["", ("Settings of every run (prompts, max length, batch size, seed, GPU, library versions) are in "
                   "`results/<model>/results.json` under `model` and `run`.")]
    return "\n".join(lines) + "\n", summary


def write(results_dir: str | Path, tasks_cfg: dict, suites: list[str]) -> Path:
    results_dir = Path(results_dir)
    records = load_records(results_dir)
    if not records:
        raise SystemExit(f"No results in {results_dir}: run `arbench run` first")
    markdown, summary = build(records, tasks_cfg, suites)
    (results_dir / "leaderboard.md").write_text(markdown, encoding="utf-8")
    columns = list(dict.fromkeys(k for row in summary for k in row))
    with open(results_dir / "summary.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summary)
    with open(results_dir / "scores_all.csv", "w", encoding="utf-8", newline="") as out:
        out.write("model,suite,task,subset,split,metric,value\n")
        for path in sorted(results_dir.glob("*/scores.csv")):
            lines = path.read_text(encoding="utf-8").splitlines()[1:]
            out.writelines(line + "\n" for line in lines)
    return results_dir / "leaderboard.md"
