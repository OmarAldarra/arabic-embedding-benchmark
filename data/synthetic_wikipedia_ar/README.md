# Synthetic Arabic Wikipedia retrieval set

Evaluation splits (dev and test) of the set made with the subtask 2 pipeline,
[arabic-synthetic-embedding-data](https://github.com/OmarAldarra/arabic-synthetic-embedding-data),
copied from its commit `fa57ec8`.

| File | Content |
|---|---|
| `corpus.jsonl` | 691 passages from 194 Arabic Wikipedia articles (`_id`, `title`, `text`) |
| `queries.jsonl` | 249 LLM-generated queries (dev 112, test 137), with their type in `metadata` |
| `qrels/dev.tsv`, `qrels/test.tsv` | One relevant passage per query |
| `human_review_eval_60.csv` | **Human review** of 60 dev and test queries (20 per type); used for the reviewed task |
| `review_sample.csv` | Earlier quality review of a 99-query sample, made with an LLM (Claude), not by a person |
| `SOURCES.tsv` | The Wikipedia articles used |
| `config_used.yaml` | The pipeline settings that produced the set |

- **License:** the texts come from Arabic Wikipedia (CC BY-SA 4.0).
- **How it was made and its caveats:** [METHODOLOGY.md](../../METHODOLOGY.md), section 3.
  The caveats include the round-trip filter with multilingual-e5-base.
- **Do not edit these files by hand.** Regenerate them with the pipeline and copy them again.
  The benchmark hashes this folder, so changed data is never mixed with cached results.
