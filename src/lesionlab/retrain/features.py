"""512 numbers per photo from a ResNet-18 that has only ever seen ImageNet.

It never saw a skin lesion, so nothing about a gate or final-check lesion can leak through it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from lesionlab.data.images import eval_transform

SIZE, WIDTH = 224, 512


def imagenet_body() -> nn.Module:
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Identity()
    return net.eval()


@torch.inference_mode()
def extract(net: nn.Module, images: np.ndarray, batch: int = 32) -> np.ndarray:
    transform, out = eval_transform(SIZE), np.empty((len(images), WIDTH), np.float32)
    for start in range(0, len(images), batch):
        pixels = torch.from_numpy(np.array(images[start : start + batch])).permute(0, 3, 1, 2)
        out[start : start + len(pixels)] = net(transform(pixels)).numpy()
    return out


def save(path: Path, features: np.ndarray) -> Path:
    """Written to a temporary name first, so a stopped run never leaves half a file."""
    partial = path.with_suffix(".part.npy")
    np.save(partial, features)
    partial.replace(path)
    return path
