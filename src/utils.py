"""SeedSetter utility: sets random seeds for reproducibility."""

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seed for Python random, NumPy, and PyTorch (CPU and CUDA if available).

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    print(f"Seed set to {seed}")
