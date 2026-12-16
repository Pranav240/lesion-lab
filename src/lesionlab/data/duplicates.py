"""Look for the same lesion hiding under two different IDs.

Lesion IDs only protect the split if they are complete. The official test set also uses its own
ID series (HAMTEST_...), so IDs alone cannot show that no lesion is in both sets. Images are
compared with features from an ImageNet network, averaged over the eight flips and quarter turns,
because repeat photos are often rotated. Labels are never read here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from lesionlab.data.images import eval_transform


@torch.inference_mode()
def embed(
    images: np.ndarray, batch: int = 64, net: nn.Module | None = None, size: int = 112
) -> np.ndarray:
    """Unit-length feature vector per image, the same for any flip or quarter turn."""
    if net is None:
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        net.fc = nn.Identity()
    net.eval()
    transform, out = eval_transform(size), []
    for start in range(0, len(images), batch):
        x = torch.from_numpy(np.array(images[start : start + batch])).permute(0, 3, 1, 2)
        x = transform(x)
        views = [torch.rot90(v, k, (2, 3)) for v in (x, x.flip(3)) for k in range(4)]
        features = torch.stack([net(v) for v in views]).mean(0)
        out.append(nn.functional.normalize(features, dim=1))
    return torch.cat(out).numpy()


def closest_pairs(a: np.ndarray, b: np.ndarray, top: int, same_set: bool = False) -> pd.DataFrame:
    """The ``top`` most similar (row in a, row in b) pairs by cosine similarity."""
    similarity = a @ b.T
    if same_set:
        similarity[np.tril_indices(len(a))] = -1
    best = np.argpartition(similarity, -top, axis=None)[-top:]
    rows, cols = np.unravel_index(best, similarity.shape)
    pairs = pd.DataFrame({"a": rows, "b": cols, "similarity": similarity[rows, cols]})
    return pairs.sort_values("similarity", ascending=False, ignore_index=True)
