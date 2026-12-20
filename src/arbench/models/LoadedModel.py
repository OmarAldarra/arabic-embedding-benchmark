from dataclasses import dataclass
from typing import Any

import numpy as np

from arbench.models.enums import DocumentTypeEnum


@dataclass
class LoadedModel:
    """A model ready to evaluate, whatever its loader.

    mteb_model  the object MTEB evaluates (it has an `encode` method in MTEB's format)
    info        the settings that are saved with the results (revision, prompts, max length...)
    encode()    plain texts in, vectors out; used for the efficiency timings
    """

    spec: dict
    mteb_model: Any
    info: dict

    def encode(self, texts: list[str], kind: str, batch_size: int = 32) -> np.ndarray:
        """Encode plain texts as queries or documents, with the same prompts as in the evaluation."""
        from datasets import Dataset
        from mteb._create_dataloaders import create_dataloader
        from mteb.types import PromptType

        prompt_type = PromptType.query if kind == DocumentTypeEnum.QUERY.value else PromptType.document
        loader = create_dataloader(
            Dataset.from_dict({"id": [str(i) for i in range(len(texts))], "text": list(texts)}),
            task_metadata=efficiency_task_metadata(),
            prompt_type=prompt_type,
            batch_size=batch_size,
        )
        embeddings = self.mteb_model.encode(
            loader, task_metadata=efficiency_task_metadata(), hf_split="test", hf_subset="default",
            prompt_type=prompt_type, batch_size=batch_size,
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
    """A model name made safe for a folder name."""
    return name.replace("/", "__").replace(" ", "_")
