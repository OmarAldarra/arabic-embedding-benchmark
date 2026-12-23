# Methodology

This document says what the benchmark measures, on which data, how scores are computed and
combined, and which settings are fixed so that models are compared fairly. The README says how
to run it.

Contents

1. Goal and scope
2. Task types and why they are included
3. Datasets
4. Quality metrics
5. Efficiency metrics
6. Final score and weights
7. Fair comparison: fixed and logged settings
8. Hardware and run settings
9. Validation against published scores
10. Adding a model
11. Adding a dataset
12. Known limitations and next steps

---

## 1. Goal and scope

The goal is to choose embedding models for **Arabic retrieval-augmented generation (RAG)**:
given a user question, find the passages that hold the answer.

- **Arabic first.** Most tasks and most of the final score are Arabic. Modern Standard Arabic
  (MSA) is covered by every Arabic task. Dialects are covered only partly (section 12).
- **English second.** A small English suite (10% of the final score) checks that a model does
  not fail on English, because real document collections mix the two languages.
- **Retrieval first.** Retrieval and reranking make up 80% of the final score. STS is kept with a
  small weight; classification and clustering are left out (section 2).
- **Quality and cost together.** Every model is timed on the same texts and hardware, because
  a slightly better model that is ten times slower may be the wrong choice.

The benchmark builds on **MTEB** (Massive Text Embedding Benchmark, pinned to `mteb==2.28.9`).
MTEB loads the public datasets, encodes the texts, searches and computes the quality metrics.
Our code adds:

- one model interface for Hugging Face and API models;
- our own synthetic Arabic set, run as an MTEB task;
- the efficiency measurements;
- logging of every setting;
- the results files, the final score and the leaderboard;
- the validation against published scores.

Because MTEB computes the scores, results stay comparable with the public MTEB leaderboard
when the same model, revision, prompts and task are used.

## 2. Task types and why they are included

| Suite | Task type | Role in RAG | Weight |
|---|---|---|---|
| `arabic_retrieval` | Retrieval: question → passages from a large corpus | First stage of RAG: finding the passage that holds the answer | 0.45 |
| `synthetic` | Retrieval, on our own Arabic Wikipedia set | The same, on data made with the subtask 2 pipeline, which we control | 0.20 |
| `arabic_reranking` | Reranking: order a short list of candidates for each question | Second stage: putting the best passage first among close candidates | 0.15 |
| `arabic_sts` | Semantic textual similarity: score sentence pairs, compared with human scores | Indirect: general sense of meaning; also useful for deduplication | 0.10 |
| `english_retrieval` | Retrieval in English | Mixed-language collections | 0.10 |

Why other MTEB task types are **not** included:

- **Classification, clustering, pair classification and bitext mining** measure other uses of
  embeddings. A model that is good at them is not necessarily good at retrieval, and the RAG
  goal does not need them.
- **STS** is kept, with a small weight, as a sanity check of general Arabic understanding.
  Its link to retrieval quality is weak.

## 3. Datasets

All public datasets are loaded through MTEB at the dataset revision pinned in MTEB 2.28.9, so
every run uses exactly the same data. Sizes are from MTEB's dataset statistics, for the subset
and split we use.

### Arabic retrieval (`arabic_retrieval`)

| Task | Subset / split | Data | Size |
|---|---|---|---|
| MIRACLRetrievalHardNegatives | `ar` / dev | Native Arabic questions about Arabic Wikipedia, relevance judged by native speakers | 1,000 queries, ~191k passages, ~2 relevant per query |
| MLQARetrieval | `ara-ara` / test | Arabic questions about Arabic Wikipedia paragraphs (MLQA, extractive QA turned into retrieval) | |
| XPQARetrieval | `ara-ara` / test | Real product questions and answers from e-commerce sites | 750 queries, 1,493 answers |
| SadeemQuestionRetrieval.v2 | default / test | Arabic questions to retrieve the article that answers them | 2,089 queries, 18,174 documents |
| WebFAQRetrieval | `ara` / test | Questions and answers from Arabic FAQ pages on the web | 10,000 queries, ~141k answers |

Notes:

- **MIRACL hard-negatives version.** The corpus holds, for each query, the top 250 passages
  pooled from BM25, multilingual-e5-large and e5-mistral, not the full Arabic Wikipedia.
  - This makes the task much cheaper to run.
  - The scores are **not comparable** with scores on the full MIRACL corpus, such as published
    BM25 baselines.
  - Because two of the pooling models are e5 models, the hard negatives are hard for models of
    that family in particular.
- The five tasks cover different domains: encyclopaedia, products, community questions and
  web FAQs. A model that wins only on Wikipedia does not win the suite.

### Synthetic Arabic set (`synthetic`)

This is our own set, made with the subtask 2 pipeline
([arabic-synthetic-embedding-data](https://github.com/OmarAldarra/arabic-synthetic-embedding-data)).
It is copied into `data/synthetic_wikipedia_ar/` from commit `fa57ec8` of that repository.

How it was made:

- 240 Arabic Wikipedia articles were cleaned and cut into 691 passages: sentence-aware chunks
  of at most 350 tokens with 50 tokens of overlap.
- An LLM wrote three kinds of query for each passage: a factual question, a keyword query and a
  paraphrase.
- Queries were filtered in four ways:
  - length and Arabic ratio;
  - lexical overlap with the passage;
  - near-duplicates;
  - an LLM judge.
- Dev and test queries were also filtered by a **round-trip check**: a query was kept only if
  `intfloat/multilingual-e5-base` ranked its passage in the top 20.

| Split | Queries | factual / keyword / paraphrase | Flagged as dialect | Relevant per query |
|---|---|---|---|---|
| dev | 112 | 39 / 36 / 37 | 6 | 1 |
| test | 137 | 48 / 40 / 49 | 13 | 1 |

The corpus has 691 passages. Both splits are evaluated, and the task score is their mean.

Two tasks are built from this set:

- **SyntheticWikiArRetrieval**: all dev and test queries.
- **SyntheticWikiArReviewedRetrieval**: only the queries that passed every criterion of the
  human review (answerable, natural, right type), with the same corpus: 50 queries
  (22 dev, 28 test).

Caveats, which a reader of the results must know:

1. **The round-trip filter favours the filter model.** The test queries are, by construction,
   queries that multilingual-e5-base can already answer within the top 20. That model, and
   models trained in a similar way, are advantaged on this set, and the hardest queries were
   removed.
   - The task entries carry `selected_with: intfloat/multilingual-e5-base`.
   - Results show the task under "Not zero-shot on" for that model.
   - Read this suite as a check on our own domain, not as an unbiased ranking. This is one
     reason its weight is 0.20 and not more.
2. **The human-reviewed subset is small, and has one reviewer.**
   - A person reviewed a random sample of 60 dev and test queries, 20 of each type
     (`human_review_eval_60.csv`). The rules are in the subtask 2 repository,
     `sample/wikipedia_ar/REVIEW_GUIDE_AR.md`.
   - 55 rows were judged independently. For 5 rows the reviewer had seen an LLM's suggestion
     first; they are marked `Omar+Claude`.
   - 83.3% passed all three criteria (50 of 60; 95% interval 72–91%). By type: factual 85%,
     keyword 90%, paraphrase 75%.
   - The main problems found: questions that depend on the passage ("this dessert", "last
     academic year"), and paraphrases that drift from what the passage says.
   - With 50 queries, scores on the reviewed task have a wide margin of error. There is one
     reviewer, so agreement between reviewers is not measured.
   - An earlier review of 99 queries from all splits was made with an LLM (Claude) and is kept
     in `review_sample.csv` for comparison: 84.8% passed.
3. **The passages were chunked with the multilingual-e5-base tokenizer** (350 tokens). Models
   whose tokenizer splits Arabic into more tokens may see a passage cut at their maximum length.
   The length cap is logged (section 7).

### Arabic reranking (`arabic_reranking`)

| Task | Subset / split | Data | Size |
|---|---|---|---|
| MIRACLReranking | `ar` / dev | MIRACL Arabic questions, each with a candidate list to reorder | 2,896 queries, ~217k candidates |
| NamaaMrTydiReranking | default / test | Mr. TyDi Arabic test questions, with candidates to reorder | 918 queries, 4,585 candidates |

In reranking, each query has its own list of candidates. The model scores each candidate by
embedding similarity, and the list is scored with the same retrieval metrics.

### Arabic STS (`arabic_sts`)

| Task | Subset / split | Data | Size |
|---|---|---|---|
| STS17 | `ar-ar` / test | Short Arabic sentence pairs, similarity scored by people | 250 pairs |
| STS22.v2 | `ar` / test | Pairs of Arabic news articles, similarity scored by people | 193 pairs |

The STS22 articles are long (about 1,760 characters on average), so the length cap changes
the scores of this task.

### English retrieval (`english_retrieval`)

| Task | Subset / split | Data | Size |
|---|---|---|---|
| MLQARetrieval | `eng-eng` / test | English questions about English Wikipedia paragraphs | |
| MultilingualNanoMSMARCORetrieval | `en` / test | Real Bing search queries, web passages | 50 queries, 5,043 passages |

NanoMSMARCO is small (50 queries), which is enough for a check but not for fine distinctions.

### Dialects

- MTEB has no public Arabic retrieval task built on dialect queries.
- In the synthetic set, 19 of the 249 evaluation queries were flagged as dialect by the
  pipeline's simple word-list check.
- That is too few to report a separate dialect score. See section 12.

## 4. Quality metrics

MTEB computes every metric. `src/arbench/helpers/metrics.py` holds an independent implementation of the
retrieval metrics. The tests check it against two other libraries (ranx and pytrec_eval), and
check MTEB's scores against it on the same model and data (`tests/test_pipeline.py`).

For one query, let R be its set of relevant documents and d1, d2, … the ranked results, cut at
k:

| Metric | Definition |
|---|---|
| Recall@k | relevant documents in the top k, divided by \|R\| |
| Precision@k | relevant documents in the top k, divided by k |
| Hit rate@k (Hit@k) | 1 if any relevant document is in the top k, else 0 |
| MRR@k | 1 / rank of the first relevant document in the top k (0 if none) |
| MAP@k | the sum of Precision@i over the ranks i ≤ k that hold a relevant document, divided by \|R\| |
| nDCG@k | DCG@k / ideal DCG@k |

nDCG uses **linear gain**: DCG@k = Σ rel(di) / log2(i + 1), where rel is the relevance label.
This is the same as MTEB and pytrec_eval. Some libraries use the exponential gain 2^rel − 1,
which gives different numbers when labels are above 1.

Every metric is averaged over the queries that have at least one relevant document. Ties in
the scores are broken by document id, so results are deterministic.

Reported for retrieval and reranking:

- saved in `results.json` and `scores.csv`: nDCG@10, MAP@10/100/1000, MRR@10,
  Recall@1/5/10/20/100, Hit@1/5/10 and Precision@1/5 (the list is `KEEP_METRICS` in
  `src/arbench/controllers/EvaluationController.py`; MTEB computes more, which can be added there);
- the leaderboard shows R@1, R@5, R@10, Hit@5, MRR@10, nDCG@10 and MAP@100.

Main metric of each suite:

- **Retrieval and reranking: nDCG@10.** It rewards putting the relevant passage first and also
  counts the rest of the top 10, which a RAG prompt usually holds. It is MTEB's main metric for
  these tasks, so it can be compared with the public leaderboard.
  - For RAG with a small context window, also read **Recall@5 and Recall@10**: how often the
    answer reaches the LLM at all.
  - **MRR@10** shows how often it is first.
- **STS: Spearman correlation** between the cosine similarity of the two embeddings and the
  human scores (`cosine_spearman`).

Each task's score is the mean over the subsets and splits listed in `configs/tasks.yaml`. Each
suite's score is the mean of its task scores, each task counting equally.

## 5. Efficiency metrics

Every model is timed on the same texts: 200 queries and 640 passages sampled from the synthetic
set with a fixed seed. They are encoded with the same prompts and length cap as in the
evaluation, after a warm-up.

| Metric | How it is measured |
|---|---|
| Query latency p50 / p95 (ms) | One query at a time (batch size 1), as in online search; the time includes tokenization; the GPU is synchronized before and after |
| Document batch latency p50 / p95 (ms) | Batches of 32 passages, as when building an index |
| Throughput (docs/s) | Passages encoded divided by the total time of the document batches |
| Peak GPU memory (MB) | `torch.cuda.max_memory_allocated` during the document batches: weights plus activations |
| Model size (MB) and parameters | Sum of the model's parameter tensors, in the dtype it was loaded in |
| Embedding dimension | Length of the output vector |
| Index size (MB per 1M passages) | dimension × 4 bytes (float32, flat index) × 1,000,000 |
| Max sequence length | The model's maximum after the cap of section 7 |

Notes:

- Timings depend on the hardware. Only compare timings measured on the same machine; the
  machine is recorded with each result.
- For API models, latency includes the network and the provider's queue, and size and memory
  are unknown.

## 6. Final score and weights

```
task score   = main metric, averaged over the task's subsets and splits
suite score  = mean of the suite's task scores
final score  = Σ weight(suite) × suite score / Σ weight(suite)
```

The weights are set in `configs/tasks.yaml`: retrieval 0.45, synthetic 0.20, reranking 0.15,
STS 0.10, English 0.10. They follow the RAG goal:

- **80% retrieval-type tasks.** Arabic retrieval is the largest part, because it is the stage
  that decides whether the answer reaches the LLM.
- **Synthetic 0.20, not more.** It is our domain, but it was LLM-made and filtered with one
  model (section 3).
- **STS and English 0.10 each.** They are checks, not the goal.

Rules:

- A model gets a final score only if it has a score for every task of every weighted suite.
  Otherwise the leaderboard shows "incomplete", so a model is never helped by a missing task.
- When only some suites are run (`--suites`), the weights of those suites are divided by
  their sum.
- **The final score is a convenience, not the decision.** It averages different metrics
  (nDCG and Spearman). Decisions should be made on the per-suite and per-task tables.
- The leaderboard also gives **Borda points**, which do not depend on the scale of any
  metric: on each task, a model gets one point for every model it beats. When the final score
  and the Borda points disagree, look at the per-task table.
- Small differences are not meaningful. On sets of a few hundred queries, a difference of one
  nDCG point is often within noise (section 12).

## 7. Fair comparison: fixed and logged settings

Every setting that can change a score is either fixed for all models, or set per model and
saved with the result in `results/<model>/results.json`.

| Setting | Rule | Where it is logged |
|---|---|---|
| Data and chunking | The same pinned dataset revisions and the same passages for all models. Public tasks use the passages as each dataset provides them; the synthetic set uses the chunks described in section 3 | `run.chunking`, `tasks[].dataset_revision` |
| Max sequence length | Capped at 512 tokens for every model (`run.max_seq_length`), or the model's own maximum if smaller; a model entry can change this only with a reason | `model.max_seq_length`, `model.max_seq_length_cap` |
| Batch size | 32, or smaller for large models (memory only; it does not change the scores) | `run.batch_size` |
| Prompts / instructions | What the model's authors prescribe, e.g. e5 `query: ` / `passage: `. With the `mteb` loader these are MTEB's registered prompts, as on the public leaderboard | `model.prompts` |
| Normalization and similarity | The model's own similarity function, cosine for nearly all models; vectors are L2-normalized where the model does so | `model.similarity`, `model.normalized_by_model` |
| Model weights | Pinned to a Hub commit (`revision`) | `model.revision` |
| Seed | 42, for Python, NumPy and PyTorch, and for the efficiency sample | `run.seed` |
| Hardware and software | GPU type and count, CUDA, CPU, Python, PyTorch, transformers, sentence-transformers, MTEB, and the benchmark's git commit | `run.environment` |
| Configuration | A hash of the run settings and the model entry | `run.config_hash` |

Other rules:

- A model whose documented training data includes a benchmark task gets a **"Not zero-shot
  on"** flag for that task. The training data comes from MTEB's metadata or the
  `training_overlap` field in `configs/models.yaml`.
- Flagged scores are shown, but should not decide a choice between models.

## 8. Hardware and run settings

- **Official runs are done on one machine with one GPU** (provided by Muaz), so that the
  timings can be compared. The GPU name is saved with every result.
- `run.device: auto` uses CUDA if it is present, then Apple MPS, then the CPU.
- Results are cached per model and task (`results/mteb_cache`). A run that stops can be
  started again and does only what is missing.
  - The cache is keyed by model id and revision, not by our settings. After changing a
    model's prompts or length cap, rerun it with `--set run.overwrite_strategy=always`, or
    delete `results/mteb_cache`. Otherwise the old scores are reused.
- **Rough cost.** The largest Arabic tasks are WebFAQ (~141k passages) and MIRACL
  (~191k and ~217k passages).
  - A base-size model (~280M parameters) needs on the order of an hour per model on one
    modern GPU.
  - Large models (~560M parameters) need about two to three times as long.
- CPU runs are fine for the validation step and the synthetic suite, but too slow for the full
  benchmark.
- **Light CPU profile** (`configs/benchmark_cpu.yaml`, `configs/tasks_cpu.yaml`), for when no GPU
  is available.
  - Large tasks are cut to a fixed subsample: `max_queries` queries chosen with a fixed seed,
    every passage judged for them, and random other passages of the task up to `max_corpus`.
    Reranking tasks keep the candidate list of each chosen query. MIRACLReranking is left out
    (287k passages; reranking is optional in the task description). The synthetic set, XPQA
    and STS are kept whole.
  - About 5.4 million characters to encode per model, against about 270 million for the full
    benchmark.
  - Every model sees exactly the same subsample, so the ranking of the models is fair. Smaller
    corpora have fewer distractors, so scores are higher than on the full tasks: they are not
    comparable with the full benchmark, the public leaderboard or the validation step.
  - Code: `src/arbench/stores/tasks/subsample.py`.

## 9. Validation against published scores

To show that the pipeline reproduces known numbers, `arbench validate` reruns two known models
on public Arabic tasks and compares them with their scores in the official MTEB results
repository (`github.com/embeddings-benchmark/results`).

| Model (revision) | Run with the prompts of | Task | Published | Published with |
|---|---|---|---|---|
| multilingual-e5-small (`fd1525a`) | MTEB 2 | STS22.v2 `ar` test, Spearman | 61.44 | MTEB 1.18.0 |
| multilingual-e5-small (`fd1525a`) | MTEB 2 | MLQARetrieval `ara-ara` test, nDCG@10 | 59.42 | MTEB 2.1.17 |
| multilingual-e5-small (`fd1525a`) | MTEB 2 | HUMESTS22 `ar` test, Spearman | 28.80 | MTEB 1.34.7 |
| multilingual-e5-base (`d13f1b2`) | MTEB 2 | HUMESTS22 `ar` test, Spearman | 31.00 | MTEB 1.34.7 |
| multilingual-e5-base (`d13f1b2`) | MTEB 1.12 | STS22.v2 `ar` test, Spearman | 61.05 | MTEB 1.12.75 |
| multilingual-e5-base (`d13f1b2`) | MTEB 1.12 | STS17 `ar-ar` test, Spearman | 74.48 | MTEB 1.12.75 |

- Only published scores computed on the **same dataset revision** as MTEB 2.28.9 were used.
  Older results on other revisions were left out, because they cannot be expected to match.
- **Prompts must match the published run.**
  - In MTEB 1.12, the e5 wrapper put `query: ` in front of every sentence of an STS task.
  - MTEB 2 puts nothing there, because e5's registered prompts only name queries and documents.
  - On STS17 (short sentences) this changes e5-base by about 2 points: a first run without the
    prefix gave 76.63 against the published 74.48. On STS22 (long articles) the change is small.
  - So the e5-base scores published with MTEB 1.12 are compared with
    `e5-base-mteb1.12-prompts`: the same weights with the MTEB 1.12 prompts
    (`configs/validation_models.yaml`). Newer published scores are compared with the models as
    MTEB 2 registers them, which is also how the benchmark runs them.
  - Because two entries share the same weights and differ only in prompts, the validation run
    does not reuse MTEB's cache (`overwrite_strategy: always`).
- The validation uses each model's own maximum length (no 512 cap), as in the published runs.
- **Tolerance: ±1 point** (0.01). Small differences come from hardware, library versions and
  floating-point order.
- The result is written to `results_validation/validation.md`, and the command exits with an
  error if any score is outside the tolerance.

## 10. Adding a model

1. Add an entry to `configs/models.yaml`. The fields are documented at the top of the file.

   ```yaml
   - name: my-model                  # short name, used in results and with --models
     model: org/model-id             # Hugging Face id, or the API model name
     loader: sentence_transformers   # or mteb, or openai
     revision: <commit hash>         # pin the weights
     prompts:                        # from the model card; {} if the model uses none
       query: "query: "
       document: "passage: "
     batch_size: 16                  # optional, for large models
   ```

2. Choose the loader:
   - **`mteb`** if MTEB knows the model (`python -c "import mteb; print(mteb.get_model_meta('org/model-id'))"`).
     It uses MTEB's registered prompts and settings, as on the public leaderboard.
   - **`sentence_transformers`** for any other Sentence-Transformers model. Copy the prompts
     from the model card.
     - Set `trust_remote_code: true` only for a model that needs custom code and that you trust.
   - **`openai`** for an embeddings API: OpenAI, or any OpenAI-compatible server through
     `OPENAI_BASE_URL`.
     - Put the key in `.env`, never in a config file.
     - Set `requests_per_minute` to the provider's limit.
3. If the model's card or paper says it was trained on one of the benchmark datasets, add
   `training_overlap: [TaskName]`.
4. Check the entry quickly on one small task:

   ```bash
   arbench run --models my-model --suites synthetic
   ```

5. Run the full benchmark:

   ```bash
   arbench run --models my-model
   ```

## 11. Adding a dataset

**A public MTEB task.**

1. Find its name, and the subsets and splits it has:

   ```python
   import mteb
   t = mteb.get_task("TaskName")
   print(t.metadata.eval_splits, t.hf_subsets)
   ```

2. Add it to a suite in `configs/tasks.yaml`, with `subsets:` and `splits:`.
3. Add a line on it to section 3 of this document.

**A local retrieval set.**

1. Put it in a folder in BEIR format, the format the subtask 2 pipeline exports:

   ```
   corpus.jsonl     {"_id": "...", "title": "...", "text": "..."}      one passage per line
   queries.jsonl    {"_id": "...", "text": "..."}                       one query per line
   qrels/<split>.tsv   query-id <tab> corpus-id <tab> score   (with a header line)
   ```

2. Add it to a suite. Give each local task a unique name:

   ```yaml
   - name: MyDomainRetrieval
     local_beir: data/my_domain
     splits: [test]
     description: "What the queries and passages are, and how they were made"
     review_csv: data/my_domain/review.csv        # optional: keep only reviewed queries
     selected_with: org/model-used-for-filtering  # optional: flag the model used to build it
   ```

How the data is tracked:

- The folder's content hash is used as the dataset revision, so cached results are not reused
  after the data changes.
- Keep a `SOURCES` file and a short README in the folder: where the texts come from, their
  license, and how the queries were made.

## 12. Known limitations and next steps

1. **Dialects.** No public dialect retrieval task exists in MTEB, and the synthetic set has
   only 19 dialect queries.
   - Next step: generate dialect questions with the subtask 2 pipeline (`dialect_question` in
     its config) for the same passages.
   - Then have native speakers check a sample, and add a `synthetic_dialect` suite.
2. **Larger human review.** The human review covers 60 of the 249 dev and test queries, by one
   person.
   - Next step: review all 249 (the blank sheet `human_review_eval.csv` is in the subtask 2
     repository), with a second reviewer on part of them to measure agreement.
   - Then point `review_csv` to that file.
3. **The round-trip filter** (section 3) biases the synthetic set towards multilingual-e5-base.
   A future version can filter with several different models, or keep every query that the
   LLM judge accepts.
4. **Uncertainty.** Scores are reported without confidence intervals.
   - MTEB can save per-query rankings (`prediction_folder`). A bootstrap over queries would
     give an interval for each score.
   - Until then, treat differences below about one point on sets of a few hundred queries as
     ties.
5. **Hard-negatives corpus.** MIRACL scores are on the reduced corpus (section 3), not on the
   full Arabic Wikipedia.
6. **Long documents.** All passages are short (a few hundred characters), except STS22.
   Long-document retrieval is not measured.
