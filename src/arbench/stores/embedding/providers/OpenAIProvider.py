import time

import numpy as np
from mteb.models.abs_encoder import AbsEncoder

from arbench.stores.embedding.EmbeddingInterface import EmbeddingInterface


class OpenAIProvider(EmbeddingInterface):
    """An embeddings API: OpenAI, or any OpenAI-compatible server (OPENAI_BASE_URL in .env)."""

    def load_encoder(self, spec: dict, run_cfg: dict, device: str):
        return OpenAIEncoder(spec)


class OpenAIEncoder(AbsEncoder):
    """Embeddings from an OpenAI-compatible API, through the same interface as local models.

    Texts are sent in batches, at most `requests_per_minute` requests per minute, with retries.
    Query and document prompts from the config are put in front of the text, as for local models.
    """

    def __init__(self, spec: dict):
        from mteb.models.model_meta import ModelMeta
        from openai import OpenAI

        self.spec = spec
        self.client = OpenAI(max_retries=spec.get("max_retries", 5), timeout=spec.get("timeout", 60))
        self.batch_size = spec.get("api_batch_size", 64)
        self.interval = 60 / spec["requests_per_minute"] if spec.get("requests_per_minute") else 0.0
        self.last_request = 0.0
        self.prompts = spec.get("prompts") or {}
        self.mteb_model_meta = ModelMeta.create_empty(
            overwrites={"name": spec["model"], "revision": spec.get("revision", "api"), "loader": None,
                        "embed_dim": spec.get("dimensions"), "similarity_fn_name": "cosine"}
        )

    def _wait(self):
        """Sleep so that requests are at least `interval` seconds apart."""
        if self.interval:
            delay = self.last_request + self.interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.last_request = time.monotonic()

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for start in range(0, len(texts), self.batch_size):
            batch = [t if t.strip() else " " for t in texts[start : start + self.batch_size]]
            self._wait()
            kwargs = {"model": self.spec["model"], "input": batch}
            if self.spec.get("dimensions"):
                kwargs["dimensions"] = self.spec["dimensions"]
            response = self.client.embeddings.create(**kwargs)
            out.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        vectors = np.asarray(out, dtype=np.float32)
        return vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)

    def encode(self, inputs, *, task_metadata, hf_split, hf_subset, prompt_type=None, **kwargs):
        prefix = self.prompts.get(prompt_type.value if prompt_type is not None else "query", "")
        texts = [prefix + text for batch in inputs for text in batch["text"]]
        return self.embed(texts)
