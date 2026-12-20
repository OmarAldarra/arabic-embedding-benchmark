"""Benchmark tasks: public MTEB tasks plus local retrieval sets in BEIR format.

Tasks are grouped in suites (configs/tasks.yaml). Each suite has one main metric and a weight
in the final score. Public tasks come from the MTEB library, restricted to the subsets and
splits listed in the config. Local tasks (the synthetic Arabic set) are read from a folder with
corpus.jsonl, queries.jsonl and qrels/<split>.tsv, the format the data pipeline exports.
"""
import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TaskSpec:
    suite: str
    name: str
    main_metric: str
    task: object                      # an mteb AbsTask
    subsets: list[str] | None = None  # None = all subsets the task has
    splits: list[str] | None = None
    source: str = "mteb"              # "mteb" or "local"
    notes: dict = field(default_factory=dict)


def read_beir(folder: Path, split: str, keep_queries: set[str] | None = None):
    """Return (corpus, queries, qrels) of one split of a BEIR folder."""
    corpus = [json.loads(line) for line in (folder / "corpus.jsonl").read_text(encoding="utf-8").splitlines()]
    queries = {}
    for line in (folder / "queries.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        queries[record["_id"]] = record
    qrels: dict[str, dict[str, int]] = {}
    with open(folder / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if keep_queries is None or row["query-id"] in keep_queries:
                qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    missing = [q for q in qrels if q not in queries]
    if missing:
        raise ValueError(f"{len(missing)} qrels queries are not in queries.jsonl, e.g. {missing[0]}")
    return corpus, {q: queries[q] for q in qrels}, qrels


def reviewed_query_ids(review_csv: Path, criteria=("answerable", "natural", "type_ok")) -> set[str]:
    """Query ids that a reviewer marked 1 on every criterion."""
    with open(review_csv, encoding="utf-8-sig", newline="") as f:
        return {r["query_id"] for r in csv.DictReader(f) if all((r.get(c) or "").strip() == "1" for c in criteria)}


def folder_hash(folder: Path, extra: str = "") -> str:
    """Short content hash, used as the dataset revision so cached results expire when the data changes."""
    digest = hashlib.sha1(extra.encode())
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def make_local_retrieval_task(name: str, folder: str | Path, splits: list[str], review_csv: str | Path | None = None,
                              description: str = ""):
    """Build an MTEB retrieval task class for a local BEIR folder and return an instance."""
    from datasets import Dataset
    from mteb.abstasks.retrieval import AbsTaskRetrieval
    from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
    from mteb.abstasks.task_metadata import TaskMetadata

    folder = Path(folder)
    review_csv = Path(review_csv) if review_csv else None
    revision = folder_hash(folder, extra=str(review_csv.read_bytes() if review_csv else b""))
    metadata = TaskMetadata(
        name=name,
        description=description or f"Local retrieval set in BEIR format from {folder}",
        reference=None,
        dataset={"path": str(folder), "revision": revision},
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=list(splits),
        eval_langs=["ara-Arab"],
        main_score="ndcg_at_10",
        date=None,
        domains=["Encyclopaedic", "Written"],
        task_subtypes=["Question answering"],
        license="cc-by-sa-4.0",
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="LM-generated and verified",
        bibtex_citation="",
    )

    def load_data(self, **kwargs):
        if self.data_loaded:
            return
        keep = reviewed_query_ids(review_csv) if review_csv else None
        self.dataset = {"default": {}}
        for split in self.metadata.eval_splits:
            corpus, queries, qrels = read_beir(folder, split, keep)
            self.dataset["default"][split] = RetrievalSplitData(
                corpus=Dataset.from_list(
                    [{"id": d["_id"], "title": d.get("title", ""), "text": d["text"]} for d in corpus]
                ),
                queries=Dataset.from_list([{"id": q, "text": r["text"]} for q, r in queries.items()]),
                relevant_docs=qrels,
                top_ranked=None,
            )
        self.data_loaded = True

    task_class = type(name, (AbsTaskRetrieval,), {"metadata": metadata, "load_data": load_data})
    return task_class()


def load_mteb_task(name: str, subsets: list[str] | None, splits: list[str] | None):
    import mteb

    return mteb.get_task(name, hf_subsets=subsets, eval_splits=splits)


def _union(a: list[str] | None, b: list[str] | None) -> list[str] | None:
    return None if a is None or b is None else sorted(set(a) | set(b))


def build_tasks(tasks_cfg: dict, suites: list[str] | None = None, only: list[str] | None = None) -> list[TaskSpec]:
    """Create every task of the selected suites. `only` keeps tasks by name (for quick runs).

    A task listed in two suites (e.g. MLQARetrieval with an Arabic and an English subset) is
    loaded and evaluated once, with the union of the subsets and splits; each suite then keeps
    only its own subsets and splits when the scores are read.
    """
    entries = []
    for suite_name, suite in tasks_cfg["suites"].items():
        if suites and suite_name not in suites:
            continue
        for entry in suite["tasks"]:
            if not only or entry["name"] in only:
                entries.append((suite_name, suite, entry))
    if not entries:
        raise SystemExit("No task selected: check --suites / --tasks against configs/tasks.yaml")

    wanted: dict[str, tuple] = {}
    for _, _, entry in entries:
        name = entry["name"]
        subsets, splits = entry.get("subsets"), entry.get("splits")
        if name in wanted:
            if "local_beir" in entry:
                raise SystemExit(f"Local task {name} is listed twice; give each local task its own name")
            subsets, splits = _union(wanted[name][0], subsets), _union(wanted[name][1], splits)
        wanted[name] = (subsets, splits, entry)

    tasks = {}
    for name, (subsets, splits, entry) in wanted.items():
        if "local_beir" in entry:
            tasks[name] = make_local_retrieval_task(
                name, entry["local_beir"], splits or ["test"], entry.get("review_csv"), entry.get("description", "")
            )
        else:
            tasks[name] = load_mteb_task(name, subsets, splits)

    return [
        TaskSpec(
            suite=suite_name, name=entry["name"], main_metric=entry.get("main_metric", suite["main_metric"]),
            task=tasks[entry["name"]], subsets=entry.get("subsets"), splits=entry.get("splits"),
            source="local" if "local_beir" in entry else "mteb",
            notes={k: v for k, v in entry.items() if k in ("description", "review_csv", "local_beir", "selected_with")},
        )
        for suite_name, suite, entry in entries
    ]


def unique_tasks(specs: list[TaskSpec]) -> list:
    """The task objects to evaluate, each once."""
    seen, tasks = set(), []
    for spec in specs:
        if id(spec.task) not in seen:
            seen.add(id(spec.task))
            tasks.append(spec.task)
    return tasks
