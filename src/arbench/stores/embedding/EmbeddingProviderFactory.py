import os

from arbench.models import LoadedModel
from arbench.models.enums import LoaderEnum
from arbench.stores.embedding.providers import MTEBProvider, OpenAIProvider, SentenceTransformersProvider


class EmbeddingProviderFactory:
    """Pick the provider named by a model's `loader:` and turn the model entry into a LoadedModel.

    Every model goes through load_model, so all models are loaded, capped and logged the same way.
    """

    def create(self, loader: str):
        if loader == LoaderEnum.MTEB.value:
            return MTEBProvider()
        if loader == LoaderEnum.SENTENCE_TRANSFORMERS.value:
            return SentenceTransformersProvider()
        if loader == LoaderEnum.OPENAI.value:
            return OpenAIProvider()
        raise ValueError(f"Unknown loader {loader!r}: use one of {[e.value for e in LoaderEnum]}")

    def load_model(self, spec: dict, run_cfg: dict, device: str) -> LoadedModel:
        loader = spec.get("loader", LoaderEnum.SENTENCE_TRANSFORMERS.value)
        is_api = loader == LoaderEnum.OPENAI.value
        cap = spec.get("max_seq_length", run_cfg.get("max_seq_length"))
        mteb_model = self.create(loader).load_encoder(spec, run_cfg, device)

        st_model = self.sentence_transformer(mteb_model)
        meta = getattr(mteb_model, "mteb_model_meta", None)
        prompts = getattr(mteb_model, "model_prompts", None) or spec.get("prompts")
        info = {
            "name": spec.get("name", spec["model"]),
            "model": spec["model"],
            "loader": loader,
            "revision": spec.get("revision") or getattr(meta, "revision", None),
            "prompts": dict(prompts) if prompts else None,
            "max_seq_length": spec.get("max_seq_length") if is_api else self.apply_max_length(st_model, cap),
            "max_seq_length_cap": cap,
            "embedding_dim": spec.get("dimensions") or (st_model.get_sentence_embedding_dimension() if st_model else None)
            or getattr(meta, "embed_dim", None),
            "normalized_by_model": True if is_api else self.normalizes(st_model),
            "similarity": getattr(st_model, "similarity_fn_name", None) or getattr(meta, "similarity_fn_name", None)
            or "cosine",
            "training_datasets": sorted(getattr(meta, "training_datasets", None) or []) or None,
            **({"n_parameters": None, "size_mb": None, "dtype": None} if is_api else self.size_info(st_model)),
        }
        if is_api:
            info["api_base_url"] = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        return LoadedModel(spec=spec, mteb_model=mteb_model, info=info)

    @staticmethod
    def sentence_transformer(mteb_model):
        """The SentenceTransformer inside an MTEB wrapper, if there is one."""
        inner = getattr(mteb_model, "model", None)
        return inner if inner is not None and hasattr(inner, "max_seq_length") else None

    @staticmethod
    def apply_max_length(st_model, cap: int | None) -> int | None:
        """Lower the model's maximum input length to `cap` tokens; return the length in use."""
        if st_model is None:
            return None
        if cap and (st_model.max_seq_length is None or st_model.max_seq_length > cap):
            st_model.max_seq_length = cap
        return st_model.max_seq_length

    @staticmethod
    def size_info(st_model) -> dict:
        if st_model is None:
            return {"n_parameters": None, "size_mb": None, "dtype": None}
        params = list(st_model.parameters())
        return {
            "n_parameters": int(sum(p.numel() for p in params)),
            "size_mb": round(sum(p.numel() * p.element_size() for p in params) / 2**20, 1),
            "dtype": str(params[0].dtype).replace("torch.", "") if params else None,
        }

    @staticmethod
    def normalizes(st_model) -> bool | None:
        """True if the model ends with a Normalize layer (its vectors have length 1)."""
        if st_model is None:
            return None
        return any(type(module).__name__ == "Normalize" for module in st_model)
