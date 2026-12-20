"""Image cache, transforms and dataset.

Images are read straight from the Dataverse zips, resized once to 256 px high (4:3 kept, so
256 x 341) and stored as one uint8 array. That makes every epoch cheap and gives every model
exactly the same pixels.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

HEIGHT, WIDTH = 256, 341
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

HAM_ZIPS = ("HAM10000_images_part_1.zip", "HAM10000_images_part_2.zip")
TEST_ZIPS = ("ISIC2018_Task3_Test_Images.zip",)


def index_zips(paths: Sequence[Path]) -> dict[str, tuple[Path, str]]:
    """Map image_id to (zip, member), skipping macOS resource files."""
    found: dict[str, tuple[Path, str]] = {}
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                p = PurePosixPath(name)
                if p.suffix.lower() != ".jpg" or "__MACOSX" in p.parts or p.name.startswith("._"):
                    continue
                if p.stem in found:
                    raise ValueError(f"{p.stem} appears twice in the archives")
                found[p.stem] = (path, name)
    return found


def build_cache(zips: Sequence[Path], image_ids: Sequence[str], out: Path) -> Path:
    """Write ``out`` (.npy, uint8, N x H x W x 3) in the order of ``image_ids``."""
    where = index_zips(zips)
    missing = [i for i in image_ids if i not in where]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images not in the archives, e.g. {missing[:3]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.npy")
    shape = (len(image_ids), HEIGHT, WIDTH, 3)
    array = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8, shape=shape)
    handles = {p: zipfile.ZipFile(p) for p in {w[0] for w in where.values()}}
    try:
        for row, image_id in enumerate(image_ids):
            path, member = where[image_id]
            with Image.open(io.BytesIO(handles[path].read(member))) as im:
                resized = im.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC)
            array[row] = np.asarray(resized)
    finally:
        for h in handles.values():
            h.close()
    array.flush()
    del array
    partial.replace(out)
    pd.Series(list(image_ids), name="image_id").to_csv(out.with_suffix(".ids.csv"), index=False)
    return out


def open_cache(path: Path, image_ids: Sequence[str]) -> np.ndarray:
    """Open a cache and refuse it if its order does not match the metadata."""
    stored = pd.read_csv(path.with_suffix(".ids.csv"))["image_id"].tolist()
    if stored != list(image_ids):
        raise ValueError(f"{path.name} was built for a different image list; rebuild it")
    return np.load(path, mmap_mode="r")


class RandomQuarterTurn(torch.nn.Module):
    """Rotate by 0, 90, 180 or 270 degrees.

    Free-angle rotation would leave black corners that the model never sees at test time.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.rot90(x, int(torch.randint(4, ())), dims=(-2, -1))


def train_transform(size: int) -> v2.Compose:
    """Skin lesions have no natural 'up', so flips and quarter turns are safe."""
    return v2.Compose(
        [
            v2.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25), antialias=True),
            v2.RandomHorizontalFlip(),
            RandomQuarterTurn(),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform(size: int) -> v2.Compose:
    return v2.Compose(
        [
            v2.CenterCrop(HEIGHT),
            v2.Resize((size, size), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class LesionImages(Dataset):
    """Returns (image, label, row) so predictions can be matched back to their image."""

    def __init__(
        self, images: np.ndarray, labels: np.ndarray, rows: np.ndarray, transform: v2.Compose
    ) -> None:
        self.images, self.labels, self.rows, self.transform = images, labels, rows, transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, int]:
        row = int(self.rows[i])
        pixels = torch.from_numpy(np.array(self.images[row])).permute(2, 0, 1)
        return self.transform(pixels), int(self.labels[row]), row
