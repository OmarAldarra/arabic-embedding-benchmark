"""A smaller, fixed version of a retrieval or reranking task, for machines without a GPU.

configs/tasks_cpu.yaml sets `max_queries` and `max_corpus` on the large tasks. The same seed
picks the same queries and passages on every run and for every model, so the models stay
comparable with each other. The scores are not comparable with the published full-task scores.

- Queries: `max_queries` chosen at random (fixed seed) among the queries with judgments.
- Retrieval corpus: every passage judged for the chosen queries, then random other passages of
  the task's corpus up to `max_corpus` in all. The other passages are the distractors.
- Reranking (tasks with a candidate list per query): the candidates of the chosen queries;
  `max_corpus` is not used, because each query keeps its whole list.
"""
import logging
import random

log = logging.getLogger(__name__)


def subsample_split(data: dict, max_queries: int | None, max_corpus: int | None, seed: int) -> dict:
    """Return a smaller copy of one split of an MTEB retrieval task (RetrievalSplitData)."""
    rng = random.Random(seed)
    qrels = data["relevant_docs"]
    top_ranked = data.get("top_ranked")
    queries, corpus = data["queries"], data["corpus"]

    query_ids = sorted(q for q in queries["id"] if q in qrels)
    if max_queries and len(query_ids) > max_queries:
        query_ids = sorted(rng.sample(query_ids, max_queries))
    chosen = set(query_ids)

    needed = {doc for q in query_ids for doc in qrels[q]}
    if top_ranked:
        needed |= {doc for q in query_ids for doc in top_ranked.get(q, [])}
        keep_docs = needed
    else:
        all_docs = corpus["id"]
        keep_docs = set(all_docs)
        needed &= keep_docs  # qrels can name passages that are not in the corpus
        if max_corpus and len(all_docs) > max_corpus:
            others = sorted(keep_docs - needed)
            fill = max(max_corpus - len(needed), 0)
            keep_docs = needed | set(rng.sample(others, min(fill, len(others))))
            if len(needed) > max_corpus:
                log.warning("The chosen queries need %d passages, more than max_corpus=%d", len(needed), max_corpus)

    corpus_ids = corpus["id"]
    small = {
        "corpus": corpus.select([i for i, doc in enumerate(corpus_ids) if doc in keep_docs]),
        "queries": queries.select([i for i, q in enumerate(queries["id"]) if q in chosen]),
        "relevant_docs": {q: qrels[q] for q in query_ids},
        "top_ranked": (
            {q: [d for d in top_ranked[q] if d in keep_docs] for q in query_ids if q in top_ranked}
            if top_ranked else None
        ),
    }
    log.info("Subsampled: %d of %d queries, %d of %d passages",
             len(small["queries"]), len(queries), len(small["corpus"]), len(corpus))
    return {**data, **small}


def apply_subsample(task, max_queries: int | None, max_corpus: int | None, seed: int = 42):
    """Make `task` load its full data, then keep only the subsample (same task object, same name)."""
    from mteb.abstasks.retrieval import AbsTaskRetrieval

    if not isinstance(task, AbsTaskRetrieval):
        raise SystemExit(f"{task.metadata.name}: max_queries / max_corpus work only for retrieval and reranking tasks")
    load_full = task.load_data

    def load_data(**kwargs):
        if task.data_loaded:
            return
        load_full(**kwargs)
        task.convert_v1_dataset_format_to_v2(num_proc=kwargs.get("num_proc"))
        for splits in task.dataset.values():
            for split, data in splits.items():
                splits[split] = subsample_split(data, max_queries, max_corpus, seed)

    # MTEB calls task.load_data(...) before evaluating and again for every model after unloading,
    # so the instance attribute replaces the method everywhere; the fixed seed gives the same subsample.
    task.load_data = load_data
    return task
