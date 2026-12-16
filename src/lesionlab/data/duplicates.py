"""Find the same lesion filed under two different IDs.

Lesion IDs only protect the split if they are complete, and the official test set has its own ID
series (HAMTEST_...), so IDs alone cannot show that no lesion is in both sets. Photos are compared
by small skin details (SIFT keypoints), in two steps:

1. Search: every keypoint looks up its closest matches in all other photos, and photos that
   collect many votes become candidates.
2. Check: a candidate only counts if its matched points also line up after one shift, rotation and
   zoom. Two different moles may look alike, but their details do not line up.

Diagnoses are never used here.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import cv2
import numpy as np
import pandas as pd

KEYPOINTS = 600  # used for the careful check
SEARCH_KEYPOINTS = 200  # the strongest ones, used for the search
NEIGHBOURS = 12
MAX_STRETCH = 3.3
# Lined-up details needed, set by looking at the pairs. Lookalikes rarely pass 7.
MAYBE_SAME = 8  # could be one lesion: never put on both sides of a split
SAME_LESION = 10  # clearly one lesion: also scored as one


class Features(NamedTuple):
    points: np.ndarray  # (n, 2) positions, strongest first
    details: np.ndarray  # (n, 128) uint8 RootSIFT descriptors


def features(image: np.ndarray) -> Features:
    """Keypoints of one RGB photo, after evening out its contrast."""
    grey = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY)
    grey = cv2.createCLAHE(3.0, (8, 8)).apply(grey)
    found, raw = cv2.SIFT_create(nfeatures=KEYPOINTS, contrastThreshold=0.01).detectAndCompute(
        grey, None
    )
    if raw is None:
        return Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8))
    strongest = np.argsort([-k.response for k in found], kind="stable")
    raw = raw[strongest]
    root = np.sqrt(raw / (raw.sum(1, keepdims=True) + 1e-7))
    points = np.array([found[i].pt for i in strongest], np.float32)
    return Features(points, np.round(root * 255).astype(np.uint8))


def all_features(images: Sequence[np.ndarray], workers: int = 4) -> list[Features]:
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(features, images))


def matching_points(a: Features, b: Features) -> int:
    """How many details of two photos line up after one shift, rotation and zoom."""
    if min(len(a.points), len(b.points)) < 8:
        return 0
    nearest = cv2.BFMatcher(cv2.NORM_L2).knnMatch(
        a.details.astype(np.float32), b.details.astype(np.float32), k=2
    )
    good = [m for m, second in nearest if m.distance < 0.8 * second.distance]
    if len(good) < 4:
        return 0
    move, kept = cv2.estimateAffinePartial2D(
        a.points[[m.queryIdx for m in good]],
        b.points[[m.trainIdx for m in good]],
        method=cv2.RANSAC,
        ransacReprojThreshold=4,
        maxIters=2000,
    )
    if move is None or not 1 / MAX_STRETCH < np.hypot(move[0, 0], move[1, 0]) < MAX_STRETCH:
        return 0
    return int(kept.sum())


def candidates(feats: Sequence[Features], per_image: int = 30, batch: int = 250) -> np.ndarray:
    """Index pairs (a < b) of photos that share the most similar details."""
    import faiss

    n = len(feats)
    details = [f.details[:SEARCH_KEYPOINTS] for f in feats]
    owner = np.repeat(np.arange(n), [len(d) for d in details])
    every = np.concatenate(details).astype(np.float32)
    # 32 numbers per detail are enough for the search; the check afterwards uses all 128.
    cells = int(np.clip(len(every) // 500, 1, 4096))
    index = faiss.index_factory(128, f"PCA32,IVF{cells},Flat")
    index.train(every[np.random.default_rng(0).permutation(len(every))[:200_000]])
    index.add(every)
    faiss.extract_index_ivf(index).nprobe = min(cells, 8)

    best = []
    for start in range(0, n, batch):
        mine = np.flatnonzero((owner >= start) & (owner < start + batch))
        if not len(mine):
            continue
        distance, found = index.search(every[mine], NEIGHBOURS)
        row = np.broadcast_to(owner[mine][:, None] - start, found.shape)
        # A detail that is equally close to many photos says little, so it gets a small vote.
        weight = np.clip(1 - distance / np.maximum(distance[:, -1:], 1), 0, None)
        keep = (found >= 0) & (owner[found] != row + start)
        votes = np.zeros((min(batch, n - start), n), np.float32)
        np.add.at(votes, (row[keep], owner[found[keep]]), weight[keep])
        top = np.argsort(-votes, axis=1)[:, :per_image]
        a, rank = np.nonzero(np.take_along_axis(votes, top, axis=1) > 0)
        best.append(np.stack([a + start, top[a, rank]], axis=1))
    return np.unique(np.sort(np.concatenate(best), axis=1), axis=0)


def find_pairs(feats: Sequence[Features], per_image: int = 30, workers: int = 4) -> pd.DataFrame:
    """All candidate pairs (a, b) with the number of details that line up."""
    pairs = candidates(feats, per_image)
    with ThreadPoolExecutor(workers) as pool:
        points = list(pool.map(lambda p: matching_points(feats[p[0]], feats[p[1]]), pairs))
    table = pd.DataFrame({"a": pairs[:, 0], "b": pairs[:, 1], "points": points})
    return table.sort_values("points", ascending=False, ignore_index=True)


def merge_groups(lesion_ids: Sequence[str], same: Sequence[tuple[str, str]]) -> dict[str, str]:
    """Give lesions that are linked, directly or through others, one shared group name."""
    parent = {x: x for x in lesion_ids}

    def root(x: str) -> str:
        while parent[x] != x:
            x = parent[x]
        return x

    for a, b in same:
        first, second = sorted((root(a), root(b)))
        parent[second] = first
    return {x: root(x) for x in lesion_ids}


def hidden_pairs(pairs: pd.DataFrame, names: Sequence[str], lesion: pd.Series) -> pd.DataFrame:
    """Photo pairs that may show one lesion although the dataset does not say so.

    ``lesion`` maps training photos to their lesion ID. Test photos are not in it, so ``lesion_b``
    stays empty for a test photo that shows a training lesion.
    """
    names = np.asarray(names)
    pairs = pairs[pairs["points"] >= MAYBE_SAME]
    out = pd.DataFrame({"image_a": names[pairs["a"]], "image_b": names[pairs["b"]]})
    out["lesion_a"], out["lesion_b"] = out["image_a"].map(lesion), out["image_b"].map(lesion)
    out["points"] = pairs["points"].to_numpy()
    out = out[out["lesion_a"].notna() & (out["lesion_a"] != out["lesion_b"])]
    return out.sort_values(["image_a", "image_b"], ignore_index=True)


def add_groups(meta: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Add ``group_id`` (never split) and ``scored_as`` (counted as one lesion)."""
    ids = meta["lesion_id"].unique()
    pairs = pairs.dropna(subset=["lesion_b"])

    def merged(least: int) -> pd.Series:
        sure = pairs[pairs["points"] >= least]
        links = list(zip(sure["lesion_a"], sure["lesion_b"], strict=True))
        return meta["lesion_id"].map(merge_groups(ids, links))

    one = merged(SAME_LESION)
    # If the two entries disagree on the diagnosis, nothing here can say which is right, so they
    # stay separate for scoring. They still share a fold.
    agreed = meta["label"].groupby(one).transform("nunique") == 1
    return meta.assign(group_id=merged(MAYBE_SAME), scored_as=one.where(agreed, meta["lesion_id"]))
