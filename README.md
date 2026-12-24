# Arabic embedding benchmark

A benchmark for choosing embedding models for Arabic retrieval-augmented generation (RAG).

- One command runs every model in a config file on every task.
- Results are saved as JSON and CSV, with a leaderboard.
- It covers Arabic retrieval, our synthetic Arabic set, reranking, STS and an English check.
- It times every model (latency, throughput, memory, size, index size).
- It is built on [MTEB](https://github.com/embeddings-benchmark/mteb), pinned to `mteb==2.28.9`.

**What is measured and why** (tasks, datasets, metrics, weights, fixed settings) is in
[METHODOLOGY.md](METHODOLOGY.md). This README covers how to run it.

## The data: full and light versions

Every task is a test: questions (or sentence pairs for STS), passages, and which passage
answers which question. The public tasks are downloaded by MTEB from the Hugging Face Hub; the
synthetic set is in this repository (`data/synthetic_wikipedia_ar/`). All Arabic data is MSA:
there is no dialect task yet.

There are two versions of the benchmark. They use the same code, models and metrics:

- **Full** (`configs/benchmark.yaml` + `configs/tasks.yaml`, the default): every task whole.
  Needs a GPU; about 650,000 passages per model. Results in `results/`.
- **Light** (`configs/benchmark_cpu.yaml` + `configs/tasks_cpu.yaml`): the large tasks cut to a
  fixed random part, the same for every model. Runs on a laptop CPU in about a day for 10
  models. Results in `results_cpu/`. Light scores compare the models with each other, but not
  with the full benchmark or the public leaderboard (section 5b).

| Suite | Task | What it is | Full: questions / passages | Light: questions / passages |
|---|---|---|---|---|
| arabic_retrieval | MIRACLRetrievalHardNegatives | human-written Arabic questions on Wikipedia | 1,000 / 192,103 | **150 / about 1,800** |
| arabic_retrieval | MLQARetrieval (Arabic) | Wikipedia questions, translated from English | 5,333 / 4,646 | **400 / 800** |
| arabic_retrieval | XPQARetrieval | real customer questions about products | 750 / 1,495 | 750 / 1,495 (whole) |
| arabic_retrieval | SadeemQuestionRetrieval.v2 | Arabic questions to articles | 2,089 / 18,174 | **300 / 1,200** |
| arabic_retrieval | WebFAQRetrieval | FAQ pages from the web | 10,000 / 142,664 | **500 / 2,500** |
| synthetic | SyntheticWikiArRetrieval | our LLM-generated questions (subtask 2) | 249 / 691 | 249 / 691 (whole) |
| synthetic | SyntheticWikiArReviewedRetrieval | the 50 that passed the human review | 50 / 691 | 50 / 691 (whole) |
| arabic_reranking | MIRACLReranking | about 100 candidates per question to order | 2,896 / 287,181 | **left out** |
| arabic_reranking | NamaaMrTydiReranking | about 5 candidates per question to order | 918 / 4,586 | **200 / about 1,000** |
| arabic_sts | STS17 | sentence pairs with a similarity score | 250 pairs | 250 pairs (whole) |
| arabic_sts | STS22.v2 | news article pairs with a similarity score | 193 pairs | 193 pairs (whole) |
| english_retrieval | MLQARetrieval (English) | Wikipedia questions | 11,582 / 9,916 | **400 / 800** |
| english_retrieval | MultilingualNanoMSMARCORetrieval | web search questions | 50 / 5,043 | **50 / 1,000** |

In bold: what the light version cuts. Its passages are every passage judged for the chosen
questions plus random other passages of the same task, so wrong answers stay in the test.

## 1. Install

You need Python 3.10 or newer and git. A GPU with CUDA is needed for the full benchmark;
a CPU is enough for steps 3 and 4.

```bash
git clone https://github.com/OmarAldarra/arabic-embedding-benchmark.git
cd arabic-embedding-benchmark
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"            # add ,api for API models: pip install -e ".[dev,api]"
```

Notes on the install:

- **PyTorch on a GPU machine.** If `python -c "import torch; print(torch.cuda.is_available())"`
  prints `False`, install the PyTorch build for your CUDA version from
  [pytorch.org](https://pytorch.org/get-started/locally/), then run the `pip install -e` line
  again.
- **Hugging Face access.** Models and datasets are downloaded from the Hugging Face Hub on the
  first run, and cached in `~/.cache/huggingface`.
  - A token is optional for public models; it gives higher download limits.
  - Set it with `hf auth login` (older versions: `huggingface-cli login`), or put
    `HF_TOKEN=...` in `.env`.
- **API models.** Copy `.env.example` to `.env` and put the key there. Never put keys in the
  configs or in git.

## 2. Check the install

```bash
pytest -q
```

All tests should pass. They use a small fake model, so they need no download and no GPU. They
also check that the metric code agrees with two independent libraries, and with MTEB.

```bash
arbench list
```

This shows the models and tasks the default config selects.

## 3. Validate: reproduce published scores (CPU is fine, about 20–40 minutes)

```bash
arbench validate
```

What it does:

- Reruns `multilingual-e5-small` and `multilingual-e5-base` on four small public Arabic tasks.
  e5-base runs twice: once as MTEB 2 runs it, and once with the prompts of the older MTEB
  version that produced some of the published scores (METHODOLOGY.md, section 9).
- Compares the scores with the numbers published in the official MTEB results.
- Writes `results_validation/validation.md`.

Every row should say `yes`, meaning the score is within ±1 point. If one says `NO`, stop and
report the table: something in the environment differs.

## 4. Quick run on the synthetic set

```bash
arbench run --models e5-small --suites synthetic
```

This takes a few minutes. It writes `results/e5-small/results.json` and the leaderboard in
`results/leaderboard.md`.

## 5. Full benchmark (on the GPU machine)

1. **Put the models in `configs/models.yaml`.** Each entry is a few lines; see
   [METHODOLOGY.md, section 10](METHODOLOGY.md#10-adding-a-model) and the field list at the
   top of the file. Pin each model's `revision` and copy its prompts from the model card.
2. **Check the selection:**

   ```bash
   arbench list
   ```

3. **Run every model on every task:**

   ```bash
   arbench run
   ```

   You can also run some models, suites or tasks at a time:

   ```bash
   arbench run --models e5-base,bge-m3
   ```

   ```bash
   arbench run --suites arabic_retrieval,synthetic
   ```

   ```bash
   arbench run --tasks STS17,STS22.v2
   ```

4. **Rebuild the tables** from all saved results (also done at the end of every run):

   ```bash
   arbench report
   ```

How long it takes, and what to do if it stops:

- A base-size model takes on the order of an hour on one GPU; a large model takes two to three
  times as long. WebFAQ and MIRACL are the largest tasks.
- If a run stops, start the same command again: tasks that are already done are not run again.
- If one model fails, the run goes on with the next one, and the error is logged.
- After changing a model's prompts or length, rerun it with
  `--set run.overwrite_strategy=always`.

Any config value can be changed for one run with `--set`:

```bash
arbench run --models bge-m3 --set run.batch_size=8 --set run.device=cuda
```

Run all official comparisons on the same machine, because timings are only comparable on the
same hardware.

## 5b. Light benchmark on a laptop without a GPU

When no GPU is available, run the light version. It finishes in about a day on a laptop CPU:

```bash
arbench run --config configs/benchmark_cpu.yaml
```

- Same code, models and metrics; the large tasks are smaller (`configs/tasks_cpu.yaml`):
  a fixed random choice of queries, every passage judged for them, and random other
  passages of the task as distractors. MIRACLReranking is left out.
- The same seed picks the same queries and passages for every model, so the models can be
  compared with each other. The scores are higher than on the full tasks and **cannot** be
  compared with the full benchmark or the public MTEB leaderboard.
- Results go to `results_cpu/`.
- Measured: `e5-small` takes 9 minutes on 4 CPU cores. A model of about 0.5 billion
  parameters takes about 15 times as long. Ten models of the current shortlist: about
  15–20 hours, plus downloading the models.
- Run it overnight with the laptop plugged in, and close other programs: the large models
  need several GB of RAM. If it stops, start the same command again; finished tasks are kept.

## 6. Outputs

```
results/
  leaderboard.md         final score, Borda points, per-suite and per-task tables, retrieval detail, efficiency
  summary.csv            one row per model: final, suite, task and efficiency numbers
  scores_all.csv         every metric of every model, task, subset and split (long format)
  config_used.yaml       the configuration of the last run
  <model>/results.json   everything about one model's run (format: schemas/results.schema.json)
  <model>/scores.csv     the same scores as a table
  mteb_cache/            MTEB's raw results, used to skip finished tasks (not in git)
```

Everything in `results/` except `mteb_cache/` is saved in git. After a run, commit and push it
so everyone sees the same numbers:

```bash
git add results results_cpu results_validation
git commit -m "Benchmark results: <models>, <machine>"
git push
```

What `results.json` holds:

- `model`: the exact settings used: Hub revision, prompts, max length, similarity,
  normalization, size and dimension.
- `run`: the seed, batch size, chunking, GPU, library versions and benchmark commit.
- `not_zero_shot_on`: the tasks a model trained on, or helped build. Read those scores with
  care.

## 7. Configuration files

| File | What it sets |
|---|---|
| `configs/benchmark.yaml` | Output folder, which suites run, fixed run settings (device, seed, batch size, length cap), efficiency settings |
| `configs/tasks.yaml` | Suites, their weights and main metric, and the tasks with their subsets and splits |
| `configs/benchmark_cpu.yaml`, `configs/tasks_cpu.yaml` | The light CPU benchmark: smaller fixed versions of the large tasks (section 5b) |
| `configs/models.yaml` | The models to compare |
| `configs/validation*.yaml` | The validation run: models, tasks, published scores and tolerance |

## 8. Repository layout

```
src/arbench/
  main.py                          the arbench command: reads the command line and calls the controllers
  controllers/                     the steps of a run
    BaseController.py              what all controllers share: config, output folder, logger, seed
    EvaluationController.py        runs MTEB on every model and task, writes results.json and scores.csv
    EfficiencyController.py        latency, throughput, memory and index size
    ReportController.py            final score, Borda points and leaderboard
    ValidationController.py        comparison with published scores
  stores/                          where models and tasks come from (one provider per source)
    embedding/                     EmbeddingInterface, EmbeddingProviderFactory and providers/:
                                   MTEBProvider, SentenceTransformersProvider, OpenAIProvider
    tasks/                         TaskInterface, TaskProviderFactory and providers/:
                                   MTEBTaskProvider, LocalBEIRTaskProvider;
                                   subsample.py: the smaller tasks of the light CPU benchmark
  models/                          data objects: TaskSpec, LoadedModel, and enums/
  helpers/
    config.py                      config loading (extends:, --set overrides, .env)
    metrics.py                     independent retrieval metric code, used to check MTEB
data/synthetic_wikipedia_ar/       synthetic Arabic retrieval set (from the subtask 2 pipeline)
schemas/results.schema.json        format of results.json
tests/                             tests; they run without downloads
```

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA out of memory` | Lower `batch_size` for that model in `configs/models.yaml`, or use `--set run.batch_size=8` |
| Download errors or HTTP 429 from Hugging Face | Log in with a token (section 1), then run the same command again |
| A task shows in the errors section of the leaderboard | Rerun only that task with `--tasks Name --set run.raise_error=true` to see the full error |
| A model needs custom code | Add `trust_remote_code: true` to its entry, only if you trust the model |
| Old scores after changing prompts | `--set run.overwrite_strategy=always`, or delete `results/mteb_cache` |
