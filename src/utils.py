"""Reproducibility helpers: seeds Python, NumPy, and PyTorch."""

import random
import numpy as np
import torch

from . import config


def set_seed(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
