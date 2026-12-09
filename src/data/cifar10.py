"""Deterministic nested CIFAR-10 splits and data-independent radial DCT modes."""
from __future__ import annotations

import hashlib
import math
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from src.utils.seed import derive_seed, make_torch_generator


@lru_cache(maxsize=2)
def _read_cifar(root, train):
    from torchvision.datasets import CIFAR10
    from torchvision.datasets.utils import check_integrity

    folder = root / CIFAR10.base_folder
    file_list = CIFAR10.train_list if train else CIFAR10.test_list
    arrays = []
    for name, md5 in file_list:
        path = folder / name
        if not check_integrity(str(path), md5):
            raise FileNotFoundError(f"Missing or invalid official CIFAR-10 batch: {path}")
        with path.open("rb") as fh:
            arrays.append(pickle.load(fh, encoding="latin1")["data"])
    return torch.from_numpy(np.concatenate(arrays).reshape(-1, 3, 32, 32))


def build_cifar10_splits(root, n_train, seed, *, include_test=False):
    if not 2 <= n_train <= 40000:
        raise ValueError("CIFAR-10 n_train must be between 2 and 40000.")
    root = Path(root).resolve()
    images = _read_cifar(root, True)
    perm = torch.randperm(len(images), generator=make_torch_generator(derive_seed(seed, "cifar_split"), "cpu"))
    indices = {
        "train": perm[:n_train],
        "val_probe": perm[40000:42500],
        "val_target": perm[42500:45000],
        "val_cal": perm[45000:50000],
    }
    train = images[indices["train"]].float().div_(255)
    mean = train.mean((0, 2, 3), keepdim=True)
    std = train.std((0, 2, 3), correction=0, keepdim=True)
    splits = {key: images[idx].float().div_(255).sub_(mean).div_(std)
              for key, idx in indices.items() if key != "train"}
    splits["train"] = train.sub_(mean).div_(std)
    splits["checksums"] = {
        key: hashlib.sha256(idx.numpy().astype("<i8").tobytes()).hexdigest()
        for key, idx in indices.items()
    }
    splits["mean"], splits["std"] = mean, std
    if include_test:
        splits["test"] = _read_cifar(root, False).float().div_(255).sub_(mean).div_(std)
    return splits


def radial_dct_modes(device):
    """Orthonormal channel-wise DCT-II columns grouped in four equal-width radial rings."""
    size = 32
    pixels = torch.arange(size, dtype=torch.float64)
    dct = torch.cos(math.pi / size * (pixels[:, None] + 0.5) * pixels[None, :])
    dct *= math.sqrt(2 / size)
    dct[:, 0] /= math.sqrt(2)
    spatial_basis = torch.kron(dct, dct)
    radius = torch.sqrt(pixels[:, None].square() + pixels[None, :].square()).flatten()
    ring = (4 * radius / (math.sqrt(2) * (size - 1))).long().clamp_max(3)
    channels = torch.eye(3, dtype=torch.float32)
    return {f"dct_ring_{band + 1}": torch.kron(channels, spatial_basis[:, ring == band].float()).to(device)
            for band in range(4)}
