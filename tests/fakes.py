"""A small fake embedding model, so tests run without downloading anything."""
import hashlib

import numpy as np
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta

from arbench.models import LoadedModel


class HashEncoder(AbsEncoder):
    """Bag of hashed words: texts that share words get similar vectors."""

    def __init__(self, name="fake/hash", dim=128):
        self.dim = dim
        self.mteb_model_meta = ModelMeta.create_empty(overwrites={"name": name, "revision": "1", "loader": None})

    def vector(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for word in text.split():
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1
        return v / (np.linalg.norm(v) + 1e-9)

    def encode(self, inputs, *, task_metadata, hf_split, hf_subset, prompt_type=None, **kwargs):
        return np.stack([self.vector(text) for batch in inputs for text in batch["text"]])


def fake_load_model(spec, run_cfg, device):
    info = {
        "name": spec["name"], "model": spec["model"], "loader": "sentence_transformers", "revision": "1",
        "prompts": None, "max_seq_length": 128, "max_seq_length_cap": run_cfg.get("max_seq_length"),
        "embedding_dim": 128, "normalized_by_model": True, "similarity": "cosine", "training_datasets": None,
        "n_parameters": 1000, "size_mb": 0.1, "dtype": "float32",
    }
    return LoadedModel(spec=spec, mteb_model=HashEncoder(name=spec["model"]), info=info)
