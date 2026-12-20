"""Efficiency measurements: latency, throughput, memory, size, dimension and index size.

All models are timed on the same texts: queries and passages from the synthetic Arabic set
(fixed sample, fixed seed), encoded with the same prompts as in the evaluation.

  query latency      one query at a time (batch size 1), as in online search: p50 and p95 in ms
  document batches   batches of `batch_size` passages, as when indexing: p50 and p95 per batch in ms
  throughput         passages per second over all document batches
  peak GPU memory    torch.cuda.max_memory_allocated during the document batches (null on CPU)
  index size         float32 flat index: dimension x 4 bytes per passage, reported per 1M passages
For API models the latency includes the network round trip and the server's queue.
"""
import json
import random
import time
from pathlib import Path

import numpy as np

from arbench.controllers.BaseController import BaseController
from arbench.models import LoadedModel
from arbench.models.enums import DocumentTypeEnum

QUERY, DOCUMENT = DocumentTypeEnum.QUERY.value, DocumentTypeEnum.DOCUMENT.value


class EfficiencyController(BaseController):
    def run(self, model: LoadedModel, batch_size: int) -> dict:
        """Time `model` on the texts named in the `efficiency:` part of the config."""
        eff_cfg = self.cfg.get("efficiency", {})
        seed = self.cfg.get("run", {}).get("seed", 42)
        queries, documents = self.sample_texts(eff_cfg["texts"], eff_cfg.get("n_queries", 200),
                                               eff_cfg.get("n_documents", 640), seed)
        result = self.measure(model.encode, queries, documents, eff_cfg.get("batch_size", batch_size),
                              eff_cfg.get("warmup", 5))
        result.update({k: model.info[k] for k in ("n_parameters", "size_mb", "max_seq_length")})
        return result

    @staticmethod
    def sample_texts(folder: str | Path, n_queries: int, n_documents: int, seed: int) -> tuple[list[str], list[str]]:
        folder = Path(folder)
        queries = [json.loads(line)["text"] for line in (folder / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
        documents = [json.loads(line)["text"] for line in (folder / "corpus.jsonl").read_text(encoding="utf-8").splitlines()]
        rng = random.Random(seed)

        def pick(items, n):  # sample with replacement only when the set is smaller than asked
            return rng.sample(items, n) if n <= len(items) else [rng.choice(items) for _ in range(n)]

        return pick(queries, n_queries), pick(documents, n_documents)

    @staticmethod
    def measure(encode, queries: list[str], documents: list[str], batch_size: int, warmup: int = 5) -> dict:
        """Time `encode(texts, kind, batch_size)` and return the efficiency metrics."""
        for text in queries[:warmup]:
            encode([text], QUERY, 1)
        encode(documents[:batch_size], DOCUMENT, batch_size)

        query_times = []
        for text in queries:
            _sync()
            start = time.perf_counter()
            vectors = encode([text], QUERY, 1)
            _sync()
            query_times.append(time.perf_counter() - start)
        dim = int(vectors.shape[1])

        on_gpu = _reset_gpu_peak()
        batch_times = []
        for start_index in range(0, len(documents), batch_size):
            batch = documents[start_index : start_index + batch_size]
            _sync()
            start = time.perf_counter()
            encode(batch, DOCUMENT, batch_size)
            _sync()
            batch_times.append(time.perf_counter() - start)

        return {
            "query_latency_ms_p50": _percentile_ms(query_times, 50),
            "query_latency_ms_p95": _percentile_ms(query_times, 95),
            "doc_batch_latency_ms_p50": _percentile_ms(batch_times, 50),
            "doc_batch_latency_ms_p95": _percentile_ms(batch_times, 95),
            "throughput_docs_per_s": round(len(documents) / sum(batch_times), 1),
            "peak_gpu_memory_mb": _gpu_peak_mb() if on_gpu else None,
            "embedding_dim": dim,
            "index_mb_per_1m_docs": round(dim * 4 * 1_000_000 / 2**20, 1),
            "n_queries_timed": len(queries),
            "n_docs_timed": len(documents),
            "batch_size": batch_size,
        }


def _sync():
    """Wait for the GPU to finish, so the timer measures the real work (GPU calls return early)."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def _reset_gpu_peak() -> bool:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            return True
    except ImportError:
        pass
    return False


def _gpu_peak_mb() -> float | None:
    import torch

    return round(torch.cuda.max_memory_allocated() / 2**20, 1)


def _percentile_ms(seconds: list[float], q: float) -> float:
    return round(float(np.percentile(np.asarray(seconds) * 1000, q)), 2)
