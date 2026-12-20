"""Fetch HAM10000 from Harvard Dataverse and check every file against its published MD5."""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

BASE = "https://dataverse.harvard.edu/api/access/datafile"


@dataclass(frozen=True)
class RemoteFile:
    file_id: int
    name: str
    md5: str
    # Dataverse converts tables to .tab; the published MD5 belongs to the original CSV.
    original: bool = False

    @property
    def url(self) -> str:
        return f"{BASE}/{self.file_id}" + ("?format=original" if self.original else "")


# doi:10.7910/DVN/DBW86T, version 4.0, CC BY-NC 4.0
TRAIN_FILES = (
    RemoteFile(4338392, "HAM10000_metadata.csv", "8f85fb1aa29d80a2797247e434deb79d", True),
    RemoteFile(3172585, "HAM10000_images_part_1.zip", "4639bfa73ab251610530a97c898e6e46"),
    RemoteFile(3172584, "HAM10000_images_part_2.zip", "da43d6cc50f6613013be07e8986b384b"),
)
TEST_FILES = (
    RemoteFile(
        6924466, "ISIC2018_Task3_Test_GroundTruth.csv", "2b5663aacc9644740f27e355cf7f369a", True
    ),
    RemoteFile(3855824, "ISIC2018_Task3_Test_Images.zip", "0488b6f65849e310857d9207daa55a21"),
)


def md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(files: tuple[RemoteFile, ...], raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for item in files:
        target = raw / item.name
        if target.exists() and md5(target) == item.md5:
            print(f"ok (cached)  {item.name}")
            continue
        partial = target.with_suffix(target.suffix + ".part")
        request = urllib.request.Request(item.url, headers={"User-Agent": "lesionlab"})
        with urllib.request.urlopen(request, timeout=120) as src, partial.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        got = md5(partial)
        if got != item.md5:
            partial.unlink()
            raise RuntimeError(f"{item.name}: MD5 {got} does not match {item.md5}")
        partial.replace(target)
        print(f"ok           {item.name}")
