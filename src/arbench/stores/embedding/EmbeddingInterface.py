from abc import ABC, abstractmethod


class EmbeddingInterface(ABC):
    """What every embedding provider must do: build the object that MTEB evaluates.

    A provider only creates the encoder. EmbeddingProviderFactory then applies the length cap,
    collects the settings to log, and wraps everything in a LoadedModel, the same way for all.
    """

    @abstractmethod
    def load_encoder(self, spec: dict, run_cfg: dict, device: str):
        """Return an MTEB encoder for the model entry `spec` of configs/models.yaml."""
