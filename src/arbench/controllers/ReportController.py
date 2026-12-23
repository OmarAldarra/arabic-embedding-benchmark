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

from arbench.controllers.BaseController import BaseController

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


class ReportController(BaseController):
    def __init__(self, cfg: dict, tasks_cfg: dict, suites: list[str]):
        super().__init__(cfg)
        self.tasks_cfg = tasks_cfg
        self.suites = suites

    # ---- files ----

    def write(self) -> Path:
        """Write leaderboard.md, summary.csv and scores_all.csv from every results.json in the output folder."""
        records = self.load_records(self.output_dir)
        if not records:
            raise SystemExit(f"No results in {self.output_dir}: run `arbench run` first")
        markdown, summary = self.build(records)
        (self.output_dir / "leaderboard.md").write_text(markdown, encoding="utf-8")
        columns = list(dict.fromkeys(k for row in summary for k in row))
        with open(self.output_dir / "summary.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(summary)
        with open(self.output_dir / "scores_all.csv", "w", encoding="utf-8", newline="") as out:
            out.write("model,suite,task,subset,split,metric,value\n")
            for path in sorted(self.output_dir.glob("*/scores.csv")):
                lines = path.read_text(encoding="utf-8").splitlines()[1:]
                out.writelines(line + "\n" for line in lines)
        return self.output_dir / "leaderboard.md"

    @staticmethod
    def load_records(results_dir: str | Path) -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(results_dir).glob("*/results.json"))]

    # ---- scores ----

    @staticmethod
    def task_scores(record: dict) -> dict[tuple[str, str], float]:
        """(suite, task) -> main score averaged over subsets and splits."""
        values = defaultdict(list)
        for row in record["tasks"]:
            values[(row["suite"], row["task"])].append(row["main_score"])
        return {key: sum(v) / len(v) for key, v in values.items()}

    @classmethod
    def suite_scores(cls, record: dict) -> dict[str, float]:
        by_suite = defaultdict(list)
        for (suite, _), score in cls.task_scores(record).items():
            by_suite[suite].append(score)
        return {suite: sum(v) / len(v) for suite, v in by_suite.items()}

    def expected_tasks(self) -> dict[str, set[str]]:
        return {s: {t["name"] for t in self.tasks_cfg["suites"][s]["tasks"]} for s in self.suites}

    def final_score(self, record: dict) -> float | None:
        """Weighted mean of suite scores; None if any task of a weighted suite is missing."""
        done = defaultdict(set)
        for suite, task in self.task_scores(record):
            done[suite].add(task)
        total, weights = 0.0, 0.0
        suite_values = self.suite_scores(record)
        for suite, names in self.expected_tasks().items():
            weight = self.tasks_cfg["suites"][suite].get("weight", 0)
            if not weight:
                continue
            if not names <= done[suite]:
                return None
            total += weight * suite_values[suite]
            weights += weight
        return total / weights if weights else None

    @classmethod
    def borda(cls, records: list[dict]) -> dict[str, int]:
        """Per task, one point for every model beaten; summed over tasks."""
        points = defaultdict(int)
        per_task = defaultdict(dict)
        for record in records:
            for key, score in cls.task_scores(record).items():
                per_task[key][record["model"]["name"]] = score
        for scores in per_task.values():
            for model, score in scores.items():
                points[model] += sum(score > other for other in scores.values())
        return dict(points)

    @staticmethod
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

    @staticmethod
    def competition_ranks(keys: list[tuple]) -> list[int]:
        """1, 1, 3 style ranks: models with equal keys share a rank."""
        return [1 + sum(other < key for other in keys) for key in keys]

    def retrieval_suites(self, records: list[dict]) -> list[str]:
        """The selected suites that hold retrieval results."""
        found = {row["suite"] for r in records for row in r["tasks"] if row.get("task_type") == "Retrieval"}
        return [s for s in self.suites if s in found]

    # ---- the leaderboard ----

    def build(self, records: list[dict]) -> tuple[str, list[dict]]:
        """Return the leaderboard Markdown and one summary row per model."""
        points = self.borda(records)
        summary = []
        for record in records:
            name = record["model"]["name"]
            summary.append({
                "model": name, "final_score": self.final_score(record), "borda_points": points.get(name, 0),
                **{f"suite:{s}": v for s, v in self.suite_scores(record).items()},
                # suite in the key: a task can be in two suites (MLQARetrieval, Arabic and English)
                **{f"task:{s}/{t}": v for (s, t), v in self.task_scores(record).items()},
                **{f"eff:{k}": v for k, v in (record.get("efficiency") or {}).items()},
                "not_zero_shot_on": ";".join(record.get("not_zero_shot_on") or []),
                "errors": len(record.get("errors") or []),
            })

        def sort_key(r):
            return (r["final_score"] is None, -(r["final_score"] or 0), -r["borda_points"])

        summary.sort(key=sort_key)
        ranks = self.competition_ranks([sort_key(r) for r in summary])

        weights = {s: self.tasks_cfg["suites"][s].get("weight", 0) for s in self.suites}
        lines = ["# Arabic embedding benchmark: results", ""]
        lines += ["Final score = weighted mean of the suite scores (weights: "
                  + ", ".join(f"{s} {w:g}" for s, w in weights.items())
                  + "; divided by their sum, so only the suites in this report count). Scores x 100. "
                  "The final score is a convenience: compare models on the per-suite and per-task tables "
                  "(see METHODOLOGY.md).", ""]
        header = ["Rank", "Model", "Final"] + self.suites + ["Borda", "Not zero-shot on"]
        rows = [[str(rank), row["model"], pct(row["final_score"]) or "incomplete"]
                + [pct(row.get(f"suite:{s}")) for s in self.suites]
                + [str(row["borda_points"]), row["not_zero_shot_on"] or "-"]
                for rank, row in zip(ranks, summary)]
        lines += table(header, rows)

        task_names = [(s, t["name"], t.get("main_metric", self.tasks_cfg["suites"][s]["main_metric"]))
                      for s in self.suites for t in self.tasks_cfg["suites"][s]["tasks"]]
        lines += ["", "## Scores per task (main metric)", ""]
        repeated = {t for _, t, _ in task_names if sum(t == other for _, other, _ in task_names) > 1}
        lines += table(["Model"] + [f"{t}, {s} ({m})" if t in repeated else f"{t} ({m})" for s, t, m in task_names],
                       [[r["model"]] + [pct(r.get(f"task:{s}/{t}")) for s, t, _ in task_names] for r in summary])

        by_name = {r["model"]["name"]: r for r in records}
        for suite in self.retrieval_suites(records):
            lines += ["", f"## Retrieval metrics, mean over the {suite} tasks", ""]
            lines += table(["Model"] + [label for _, label in RETRIEVAL_COLUMNS],
                           [[r["model"]] + [pct(self.retrieval_detail(by_name[r["model"]], suite).get(k))
                                            for k, _ in RETRIEVAL_COLUMNS] for r in summary])

        lines += ["", "## Efficiency", ""]
        eff_rows = []
        for r in summary:
            eff = by_name[r["model"]].get("efficiency") or {}
            env = by_name[r["model"]]["run"]["environment"]
            eff_rows.append([r["model"], env.get("gpu") or env.get("device")]
                            + [fmt(eff.get(k)) for k, _ in EFFICIENCY_COLUMNS])
        lines += table(["Model", "Hardware"] + [label for _, label in EFFICIENCY_COLUMNS], eff_rows)

        problems = [(r["model"]["name"], e) for r in records for e in r.get("errors") or []]
        if problems:
            lines += ["", "## Errors", ""] + [f"- {m}: {e['task']}: {e['error']}" for m, e in problems]
        lines += ["", ("Settings of every run (prompts, max length, batch size, seed, GPU, library versions) are in "
                       "`results/<model>/results.json` under `model` and `run`.")]
        return "\n".join(lines) + "\n", summary


def pct(value) -> str:
    """0.6123 -> "61.23"."""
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
    """A Markdown table as a list of lines."""
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]
