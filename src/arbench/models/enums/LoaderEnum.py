from enum import Enum


class LoaderEnum(Enum):
    """How a model is loaded (the `loader:` field of a model in configs/models.yaml)."""

    MTEB = "mteb"                                    # MTEB's registered settings for a known model
    SENTENCE_TRANSFORMERS = "sentence_transformers"  # any Sentence-Transformers model on the Hub
    OPENAI = "openai"                                # an OpenAI-compatible embeddings API
