"""Small helpers."""
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Make runs reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Use GPU if available."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
