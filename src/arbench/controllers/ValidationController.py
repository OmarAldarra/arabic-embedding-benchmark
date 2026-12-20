"""Validation: rerun known models on public tasks and compare with their published MTEB scores.

configs/validation.yaml lists the models (pinned to the revision of the published run), the
tasks, the published main scores and the tolerance. The published numbers come from the
official MTEB results repository (github.com/embeddings-benchmark/results).
"""
import json
from pathlib import Path

from arbench.controllers.BaseController import BaseController


class ValidationController(BaseController):
    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.published = cfg["validation"]["published"]
        self.tolerance = cfg["validation"]["tolerance"]

    def compare(self, records: list[dict]) -> list[dict]:
        """One row per published score: what we measured, the difference, and whether it is within tolerance."""
        ours = {}
        for record in records:
            for row in record["tasks"]:
                ours[(record["model"]["name"], row["task"], row["subset"], row["split"])] = row["main_score"]
        rows = []
        for item in self.published:
            measured = ours.get((item["model"], item["task"], item["subset"], item["split"]))
            diff = None if measured is None else measured - item["score"]
            rows.append({**item, "measured": measured, "difference": diff,
                         "ok": diff is not None and abs(diff) <= self.tolerance})
        return rows

    def to_markdown(self, rows: list[dict], environment: dict | None) -> str:
        passed = sum(r["ok"] for r in rows)
        lines = ["# Validation: published vs reproduced scores", "",
                 f"Tolerance: +/- {100 * self.tolerance:.1f} points (x 100 scale). Passed {passed} of {len(rows)}.", "",
                 "| Model | Task | Subset | Split | Metric | Published | Ours | Diff | OK | Published with |",
                 "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            ours = "missing" if r["measured"] is None else f"{100 * r['measured']:.2f}"
            diff = "" if r["difference"] is None else f"{100 * r['difference']:+.2f}"
            lines.append(f"| {r['model']} | {r['task']} | {r['subset']} | {r['split']} | {r['metric']} | "
                         f"{100 * r['score']:.2f} | {ours} | {diff} | {'yes' if r['ok'] else 'NO'} | "
                         f"mteb {r.get('mteb_version', '?')} |")
        if environment:
            lines += ["", (f"Run on {environment.get('gpu') or environment.get('device')}, "
                           f"mteb {environment.get('mteb')}, torch {environment.get('torch')}, "
                           f"sentence-transformers {environment.get('sentence_transformers')}.")]
        lines += ["", ("Sources: each published score is taken from "
                       "`github.com/embeddings-benchmark/results/results/<model>/<revision>/<task>.json`.")]
        return "\n".join(lines) + "\n"

    def write(self, rows: list[dict], environment: dict | None) -> Path:
        (self.output_dir / "validation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        path = self.output_dir / "validation.md"
        path.write_text(self.to_markdown(rows, environment), encoding="utf-8")
        return path
