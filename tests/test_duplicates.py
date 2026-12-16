import numpy as np
import torch

from lesionlab.data.duplicates import closest_pairs, embed
from lesionlab.data.images import HEIGHT, WIDTH


class Average(torch.nn.Module):
    """Stands in for the ImageNet network so the test needs no download."""

    def forward(self, x):
        return torch.nn.functional.adaptive_avg_pool2d(x, 4).flatten(1)


def _photos(n: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    coarse = rng.integers(0, 255, (n, 8, 11, 3), dtype=np.uint8)
    return coarse.repeat(32, 1).repeat(31, 2)[:, :HEIGHT, :WIDTH]


def test_turned_and_brightened_copies_are_found():
    photos = _photos(12)
    copies = np.stack([photos[3][::-1], photos[7][:, ::-1]])
    copies = (copies * 0.95).astype(np.uint8)
    a, b = embed(photos, net=Average()), embed(copies, net=Average())
    pairs = closest_pairs(a, b, top=2)
    assert {(int(r.a), int(r.b)) for r in pairs.itertuples()} == {(3, 0), (7, 1)}


def test_an_image_is_never_paired_with_itself():
    a = embed(_photos(6), net=Average())
    pairs = closest_pairs(a, a, top=10, same_set=True)
    assert (pairs["a"] < pairs["b"]).all()
