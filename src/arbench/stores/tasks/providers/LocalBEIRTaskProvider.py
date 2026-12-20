"""Local retrieval sets in BEIR format (the synthetic Arabic set), run as MTEB tasks.

A BEIR folder holds corpus.jsonl, queries.jsonl and qrels/<split>.tsv, the format the subtask 2
pipeline exports.
"""
import csv
import hashlib
import json
from pathlib import Path

from arbench.stores.tasks.TaskInterface import TaskInterface


class LocalBEIRTaskProvider(TaskInterface):
    def create(self, name: str, entry: dict, subsets: list[str] | None, splits: list[str] | None):
        return make_local_retrieval_task(name, entry["local_beir"], splits or ["test"], entry.get("review_csv"),
                                         entry.get("description", ""))


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def read_beir(folder: Path, split: str, keep_queries: set[str] | None = None):
    """Return (corpus, queries, qrels) of one split of a BEIR folder."""
    corpus = [json.loads(line) for line in read_lines(folder / "corpus.jsonl")]
    queries = {}
    for line in read_lines(folder / "queries.jsonl"):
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
