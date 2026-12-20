import logging
import random
from pathlib import Path

import numpy as np


class BaseController:
    """What every controller shares: the configuration, the output folder and the logger."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.output_dir = Path(cfg.get("output_dir", "results"))
        self.log = logging.getLogger(f"arbench.{type(self).__name__}")

    @staticmethod
    def set_seed(seed: int) -> None:
        """The same seed for Python, NumPy and PyTorch, so runs can be repeated."""
        random.seed(seed)
        np.random.seed(seed)
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass
