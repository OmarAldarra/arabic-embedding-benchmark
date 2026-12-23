# Arabic embedding benchmark

A benchmark for choosing embedding models for Arabic retrieval-augmented generation (RAG).

- One command runs every model in a config file on every task.
- Results are saved as JSON and CSV, with a leaderboard.
- It covers Arabic retrieval, our synthetic Arabic set, reranking, STS and an English check.
- It times every model (latency, throughput, memory, size, index size).
- It is built on [MTEB](https://github.com/embeddings-benchmark/mteb), pinned to `mteb==2.28.9`.

**What is measured and why** (tasks, datasets, metrics, weights, fixed settings) is in
[METHODOLOGY.md](METHODOLOGY.md). This README covers how to run it.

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
git add results results_validation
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
                                   MTEBTaskProvider, LocalBEIRTaskProvider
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
