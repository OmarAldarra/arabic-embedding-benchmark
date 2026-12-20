from arbench.stores.embedding.EmbeddingInterface import EmbeddingInterface


class MTEBProvider(EmbeddingInterface):
    """A model as registered in the MTEB library: its prompts and settings are the ones MTEB used
    for the public leaderboard, so scores are comparable with it. Use it for every model MTEB knows."""

    def load_encoder(self, spec: dict, run_cfg: dict, device: str):
        import mteb

        return mteb.get_model(spec["model"], revision=spec.get("revision"), device=device)
