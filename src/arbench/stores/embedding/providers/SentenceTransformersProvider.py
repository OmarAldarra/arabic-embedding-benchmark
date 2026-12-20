from arbench.stores.embedding.EmbeddingInterface import EmbeddingInterface


class SentenceTransformersProvider(EmbeddingInterface):
    """Any Sentence-Transformers model from the Hugging Face Hub, with the query / document
    prompts given in the config (copy them from the model card)."""

    def load_encoder(self, spec: dict, run_cfg: dict, device: str):
        from mteb.models import SentenceTransformerEncoderWrapper

        kwargs = {}
        if spec.get("trust_remote_code"):
            kwargs["trust_remote_code"] = True
        if spec.get("model_kwargs"):
            kwargs["model_kwargs"] = spec["model_kwargs"]
        return SentenceTransformerEncoderWrapper(
            spec["model"], revision=spec.get("revision"), device=device,
            model_prompts=spec.get("prompts") or None, embed_dim=spec.get("dimensions"), **kwargs,
        )
