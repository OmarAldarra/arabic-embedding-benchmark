"""Run models on every task and save the results (JSON per model, plus a CSV of all scores).

For each model: set the seeds, load it, let MTEB evaluate it on all selected tasks, keep the
metrics of the requested subsets and splits, time it (EfficiencyController), and write
results/<model>/results.json, which follows schemas/results.schema.json.
MTEB caches finished tasks in results/mteb_cache, so a stopped run continues where it stopped.
"""
import csv
import datetime as dt
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import yaml

from arbench.controllers.BaseController import BaseController
from arbench.controllers.EfficiencyController import EfficiencyController
from arbench.helpers.config import resolve_device
from arbench.models import TaskSpec, slug
from arbench.stores.embedding import EmbeddingProviderFactory
from arbench.stores.tasks import TaskProviderFactory

SCHEMA_VERSION = "1.0"
# Metrics kept from MTEB's score dictionaries (when the task reports them).
KEEP_METRICS = (
    "ndcg_at_10", "map_at_10", "map_at_100", "map_at_1000", "mrr_at_10",
    "recall_at_1", "recall_at_5", "recall_at_10", "recall_at_20", "recall_at_100",
    "hit_rate_at_1", "hit_rate_at_5", "hit_rate_at_10", "precision_at_1", "precision_at_5",
    "cosine_spearman", "cosine_pearson", "main_score",
)


class EvaluationController(BaseController):
    def __init__(self, cfg: dict, load_model=None):
        """`load_model(spec, run_cfg, device)` can be replaced, e.g. by a fake model in the tests."""
        super().__init__(cfg)
        self.load_model = load_model or EmbeddingProviderFactory().load_model

    def run_benchmark(self, models: list[dict], specs: list[TaskSpec]) -> list[dict]:
        """Every model on every task; one broken model does not stop the others."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with open(self.output_dir / "config_used.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump({**self.cfg, "models_run": [m["name"] for m in models],
                            "tasks_run": [f"{s.suite}/{s.name}" for s in specs]}, f, allow_unicode=True, sort_keys=False)
        records = []
        for spec in models:
            try:
                records.append(self.run_model(spec, specs))
            except Exception:
                self.log.exception("Model %s failed", spec["name"])
                if self.cfg["run"].get("raise_error"):
                    raise
        return records

    def run_model(self, spec: dict, specs: list[TaskSpec]) -> dict:
        import mteb
        from mteb.cache import ResultCache

        run_cfg = self.cfg["run"]
        device = resolve_device(run_cfg.get("device", "auto"))
        self.set_seed(run_cfg.get("seed", 42))
        started = dt.datetime.now(dt.timezone.utc)
        self.log.info("Loading %s (%s) on %s", spec["name"], spec["model"], device)
        model = self.load_model(spec, run_cfg, device)
        model.info["declared_training_overlap"] = spec.get("training_overlap")
        batch_size = spec.get("batch_size", run_cfg.get("batch_size", 32))

        # 1. Quality: MTEB encodes, searches and computes the metrics.
        self.log.info("Evaluating %s on %d tasks", spec["name"], len(specs))
        start = time.time()
        result = mteb.evaluate(
            model.mteb_model,
            TaskProviderFactory.unique_tasks(specs),
            encode_kwargs={"batch_size": batch_size},
            cache=ResultCache(self.output_dir / "mteb_cache"),
            overwrite_strategy=run_cfg.get("overwrite_strategy", "only-missing"),
            raise_error=run_cfg.get("raise_error", False),
            show_progress_bar=run_cfg.get("show_progress_bar", True),
        )
        rows, errors = self.extract_scores(result, specs)
        eval_seconds = round(time.time() - start, 1)
        for error in errors:
            self.log.warning("%s: %s", error["task"], error["error"])

        # 2. Cost: latency, throughput, memory.
        efficiency = None
        if self.cfg.get("efficiency", {}).get("enabled", True):
            self.log.info("Timing %s", spec["name"])
            efficiency = EfficiencyController(self.cfg).run(model, batch_size)

        # 3. Save everything, with every setting that can change a score.
        record = {
            "schema_version": SCHEMA_VERSION,
            "model": model.info,
            "run": {
                "started_at": started.isoformat(timespec="seconds"),
                "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "evaluation_seconds": eval_seconds,
                "seed": run_cfg.get("seed", 42),
                "batch_size": batch_size,
                "chunking": self.cfg.get("chunking", "passages as provided by each dataset"),
                "config_hash": self.config_hash({"run": run_cfg, "model": spec}),
                "environment": self.environment(device),
            },
            "not_zero_shot_on": self.overlap_flags(model.info, specs),
            "tasks": rows,
            "errors": errors,
            "efficiency": efficiency,
        }
        model_dir = self.output_dir / slug(spec["name"])
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "results.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        self.write_scores_csv(model_dir / "scores.csv", spec["name"], rows)
        self.log.info("Saved %s (%d scores, %d errors)", model_dir / "results.json", len(rows), len(errors))
        return record

    @staticmethod
    def extract_scores(model_result, specs: list[TaskSpec]) -> tuple[list[dict], list[dict]]:
        """Turn MTEB's results into one row per (suite, task, subset, split), keeping only what was asked."""
        rows, errors = [], []
        for task_result in model_result.task_results:
            for spec in (s for s in specs if s.name == task_result.task_name):
                for split, entries in task_result.scores.items():
                    if spec.splits and split not in spec.splits:
                        continue
                    for entry in entries:
                        subset = entry.get("hf_subset", "default")
                        if spec.subsets and subset not in spec.subsets:
                            continue
                        metrics = {k: float(entry[k]) for k in KEEP_METRICS if isinstance(entry.get(k), (int, float))}
                        if spec.main_metric not in metrics:
                            errors.append({"suite": spec.suite, "task": spec.name,
                                           "error": f"metric {spec.main_metric} missing for {subset}/{split}"})
                            continue
                        rows.append({
                            "suite": spec.suite, "task": spec.name, "task_type": spec.task.metadata.type,
                            "source": spec.source, "subset": subset, "split": split,
                            "main_metric": spec.main_metric, "main_score": metrics[spec.main_metric],
                            "metrics": metrics, "evaluation_time_s": task_result.evaluation_time,
                            "dataset_revision": task_result.dataset_revision,
                        })
        for exception in model_result.exceptions or []:
            errors.append({"suite": None, "task": getattr(exception, "task_name", "?"),
                           "error": str(getattr(exception, "exception", exception))})
        for spec in specs:
            has_rows = any(r["suite"] == spec.suite and r["task"] == spec.name for r in rows)
            if not has_rows and not any(e["task"] == spec.name for e in errors):
                errors.append({"suite": spec.suite, "task": spec.name, "error": "no scores returned"})
        return rows, errors

    @staticmethod
    def overlap_flags(info: dict, specs: list[TaskSpec]) -> list[str]:
        """Tasks on which the model's score is not a fair zero-shot score.

        Either the model reports training on the task's data (MTEB's training_datasets, or the
        training_overlap field of configs/models.yaml), or the model was used to build the task
        (the round-trip filter of the synthetic set; selected_with in configs/tasks.yaml).
        """
        seen = set(info.get("training_datasets") or [])
        seen |= set(info.get("declared_training_overlap") or [])
        flags = {spec.name for spec in specs if spec.name in seen or spec.name.split(".")[0] in seen}
        flags |= {f"{spec.name} (used to build it)" for spec in specs
                  if spec.notes.get("selected_with") and spec.notes["selected_with"] == info.get("model")}
        return sorted(flags)

    @staticmethod
    def environment(device: str) -> dict:
        """Everything about the machine and libraries that can change a score or a timing."""
        import mteb
        import sentence_transformers
        import torch
        import transformers

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        try:
            commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                    cwd=Path(__file__).parent, check=False).stdout.strip() or None
        except OSError:
            commit = None
        return {
            "device": device,
            "gpu": gpu,
            "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "cuda": torch.version.cuda,
            "cpu": platform.processor() or platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "mteb": mteb.__version__,
            "benchmark_commit": commit,
        }

    @staticmethod
    def config_hash(cfg: dict) -> str:
        return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]

    @staticmethod
    def write_scores_csv(path: Path, model_name: str, rows: list[dict]) -> None:
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "suite", "task", "subset", "split", "metric", "value"])
            for row in rows:
                for metric, value in sorted(row["metrics"].items()):
                    writer.writerow([model_name, row["suite"], row["task"], row["subset"], row["split"], metric, value])
