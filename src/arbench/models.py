"""One interface for every model, so all models are run and logged the same way.

A model entry in configs/models.yaml picks a loader:

  mteb                   the model as registered in the MTEB library, with the prompts and settings
                         MTEB used for the published leaderboard scores (use this for known models)
  sentence_transformers  any Sentence-Transformers model from the Hugging Face Hub, with the
                         query / document prompts given in the config
  openai                 an embeddings API (OpenAI or any OpenAI-compatible server)

Every loader returns a LoadedModel: the object MTEB evaluates, an `encode(texts, kind)` function
used for the efficiency measurements, and `info`, the settings that are logged with the results.
"""
import logging
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from mteb.models.abs_encoder import AbsEncoder

log = logging.getLogger(__name__)


@dataclass
class LoadedModel:
    spec: dict
    mteb_model: Any
    info: dict

    def encode(self, texts: list[str], kind: str, batch_size: int = 32) -> np.ndarray:
        """Encode plain texts as queries or documents, with the same prompts as in the evaluation."""
        from datasets import Dataset
        from mteb._create_dataloaders import create_dataloader
        from mteb.types import PromptType

        loader = create_dataloader(
            Dataset.from_dict({"id": [str(i) for i in range(len(texts))], "text": list(texts)}),
            task_metadata=efficiency_task_metadata(),
            prompt_type=PromptType.query if kind == "query" else PromptType.document,
            batch_size=batch_size,
        )
        embeddings = self.mteb_model.encode(
            loader, task_metadata=efficiency_task_metadata(), hf_split="test", hf_subset="default",
            prompt_type=PromptType.query if kind == "query" else PromptType.document, batch_size=batch_size,
        )
        if hasattr(embeddings, "cpu"):
            embeddings = embeddings.cpu().float().numpy()
        return np.asarray(embeddings, dtype=np.float32)


_EFFICIENCY_METADATA = None


def efficiency_task_metadata():
    """A retrieval task description, so models pick their retrieval prompts during timing."""
    global _EFFICIENCY_METADATA
    if _EFFICIENCY_METADATA is None:
        from mteb.abstasks.task_metadata import TaskMetadata

        _EFFICIENCY_METADATA = TaskMetadata(
            name="EfficiencyProbe", description="Texts used to time encoding.", reference=None,
            dataset={"path": "local", "revision": "1"}, type="Retrieval", category="t2t", modalities=["text"],
            eval_splits=["test"], eval_langs=["ara-Arab"], main_score="ndcg_at_10", date=None, domains=["Written"],
            task_subtypes=[], license="not specified", annotations_creators="derived", dialect=[],
            sample_creation="found", bibtex_citation="",
        )
    return _EFFICIENCY_METADATA


def slug(name: str) -> str:
    return name.replace("/", "__").replace(" ", "_")


def _sentence_transformer(mteb_model):
    """The SentenceTransformer inside an MTEB wrapper, if there is one."""
    inner = getattr(mteb_model, "model", None)
    return inner if inner is not None and hasattr(inner, "max_seq_length") else None


def _apply_max_length(st_model, cap: int | None) -> int | None:
    if st_model is None:
        return None
    if cap and (st_model.max_seq_length is None or st_model.max_seq_length > cap):
        st_model.max_seq_length = cap
    return st_model.max_seq_length


def _size_info(st_model) -> dict:
    if st_model is None:
        return {"n_parameters": None, "size_mb": None, "dtype": None}
    params = list(st_model.parameters())
    return {
        "n_parameters": int(sum(p.numel() for p in params)),
        "size_mb": round(sum(p.numel() * p.element_size() for p in params) / 2**20, 1),
        "dtype": str(params[0].dtype).replace("torch.", "") if params else None,
    }


def _normalizes(st_model) -> bool | None:
    if st_model is None:
        return None
    return any(type(module).__name__ == "Normalize" for module in st_model)


def load_model(spec: dict, run_cfg: dict, device: str) -> LoadedModel:
    loader = spec.get("loader", "sentence_transformers")
    cap = spec.get("max_seq_length", run_cfg.get("max_seq_length"))
    if loader == "mteb":
        import mteb

        mteb_model = mteb.get_model(spec["model"], revision=spec.get("revision"), device=device)
    elif loader == "sentence_transformers":
        from mteb.models import SentenceTransformerEncoderWrapper

        kwargs = {}
        if spec.get("trust_remote_code"):
            kwargs["trust_remote_code"] = True
        if spec.get("model_kwargs"):
            kwargs["model_kwargs"] = spec["model_kwargs"]
        mteb_model = SentenceTransformerEncoderWrapper(
            spec["model"], revision=spec.get("revision"), device=device,
            model_prompts=spec.get("prompts") or None, embed_dim=spec.get("dimensions"), **kwargs,
        )
    elif loader == "openai":
        mteb_model = OpenAIEncoder(spec, run_cfg)
    else:
        raise ValueError(f"Unknown loader {loader!r} for model {spec.get('name')}: use mteb, sentence_transformers or openai")

    st_model = _sentence_transformer(mteb_model)
    meta = getattr(mteb_model, "mteb_model_meta", None)
    prompts = getattr(mteb_model, "model_prompts", None) or spec.get("prompts")
    info = {
        "name": spec.get("name", spec["model"]),
        "model": spec["model"],
        "loader": loader,
        "revision": spec.get("revision") or getattr(meta, "revision", None),
        "prompts": dict(prompts) if prompts else None,
        "max_seq_length": _apply_max_length(st_model, cap) if loader != "openai" else spec.get("max_seq_length"),
        "max_seq_length_cap": cap,
        "embedding_dim": spec.get("dimensions") or (st_model.get_sentence_embedding_dimension() if st_model else None)
        or getattr(meta, "embed_dim", None),
        "normalized_by_model": _normalizes(st_model) if loader != "openai" else True,
        "similarity": getattr(st_model, "similarity_fn_name", None) or getattr(meta, "similarity_fn_name", None)
        or "cosine",
        "training_datasets": sorted(getattr(meta, "training_datasets", None) or []) or None,
        **(_size_info(st_model) if loader != "openai" else {"n_parameters": None, "size_mb": None, "dtype": None}),
    }
    if loader == "openai":
        info["api_base_url"] = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    return LoadedModel(spec=spec, mteb_model=mteb_model, info=info)


class OpenAIEncoder(AbsEncoder):
    """Embeddings from an OpenAI-compatible API, through the same interface as local models.

    Texts are sent in batches, at most `requests_per_minute` requests per minute, with retries.
    Query and document prompts from the config are put in front of the text, as for local models.
    """

    def __init__(self, spec: dict, run_cfg: dict):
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
