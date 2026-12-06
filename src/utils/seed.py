"""Deterministic seeding and RNG helpers."""

from __future__ import annotations

import hashlib
import os
import random
from typing import Any

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducible runs."""
    seed_int = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed_int)
    random.seed(seed_int)
    np.random.seed(seed_int % (2**32))
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def derive_seed(base_seed: int, *tags: Any) -> int:
    """Derive a deterministic 63-bit positive integer seed from a base seed and tags."""
    payload = "|".join([str(int(base_seed)), *(str(t) for t in tags)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def make_torch_generator(seed: int, device: torch.device | str = "cpu") -> torch.Generator:
    """Create a seeded torch.Generator on the target device."""
    gen = torch.Generator(device=str(device))
    gen.manual_seed(int(seed))
    return gen


def make_numpy_rng(seed: int) -> np.random.Generator:
    """Create a seeded NumPy Generator."""
    return np.random.default_rng(int(seed))
