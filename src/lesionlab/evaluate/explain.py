"""Where the pretrained network looks when it scores melanoma, on lesions it never trained on.

Exploratory: this is not part of docs/EVAL_PLAN.md and decides nothing. It uses cross-validation
lesions only, never the locked test set. Examples are drawn at random with a fixed seed, with right
and wrong answers shown equally, so nobody can pick the flattering ones.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lesionlab.config import MEL
from lesionlab.data.images import eval_transform
from lesionlab.evaluate.analysis import Scored, load_cv
from lesionlab.evaluate.gradcam import gradcam
from lesionlab.models.nets import ARMS, build, last_conv

ARM = "resnet18_imagenet"
SEED = 20261219
GROUPS = (
    "Melanoma, found",
    "Melanoma, missed",
    "Not melanoma, false alarm",
    "Not melanoma, cleared",
)
CELLS = 7  # the last layer of ResNet-18 sees the photo as a 7 x 7 grid
EDGE_AREA = 1 - ((CELLS - 2) / CELLS) ** 2  # share of the photo in the outer ring of cells


def group_of(scored: Scored) -> np.ndarray:
    """Index into GROUPS for every lesion."""
    melanoma = scored.y == MEL
    return np.where(melanoma, np.where(scored.flagged, 0, 1), np.where(scored.flagged, 2, 3))


def pick(scored: Scored, per_group: int, seed: int = SEED) -> pd.DataFrame:
    """Up to ``per_group`` random lesions from each group, in random order."""
    rng, group, rows = np.random.default_rng(seed), group_of(scored), []
    for g, name in enumerate(GROUPS):
        order = rng.permutation(np.flatnonzero(group == g))[:per_group]
        rows.append(scored.lesions.iloc[order][["lesion_id", "dataset"]].assign(group=name))
    return pd.concat(rows, ignore_index=True)


def edge_share(cam: np.ndarray) -> float:
    """Share of the heat in the outer ring of grid cells. NaN when there is no heat at all."""
    total = float(cam.sum())
    if total == 0:
        return float("nan")
    ring = round(cam.shape[0] / CELLS)
    return 1 - float(cam[ring:-ring, ring:-ring].sum()) / total


def heatmaps(rows: pd.DataFrame, images: np.ndarray, runs: Path) -> np.ndarray:
    """Melanoma heat for one photo per lesion, from the fold model that never saw the lesion."""
    size = ARMS[ARM].image_size
    transform, out = eval_transform(size), np.zeros((len(rows), size, size), np.float32)
    for k in sorted(rows["fold"].unique()):
        net = build(ARM, download=False)
        net.load_state_dict(torch.load(runs / ARM / f"fold{k}" / "model.pt", weights_only=True))
        where = np.flatnonzero(rows["fold"] == k)
        for part in np.array_split(where, max(1, len(where) // 32)):
            pixels = np.stack([images[i] for i in rows["row"].iloc[part]])
            x = transform(torch.from_numpy(pixels).permute(0, 3, 1, 2))
            cam, _ = gradcam(net, last_conv(ARM, net), x, torch.full((len(part),), MEL))
            out[part] = cam.numpy()
    return out


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    """Median edge share per group, with group sizes and the share an even spread would give."""
    table = rows.groupby("group", sort=False)["edge_share"].agg(
        lesions="size",
        no_heat=lambda s: int(s.isna().sum()),
        median_edge_share="median",
        mostly_edge=lambda s: float((s > EDGE_AREA).mean()),
    )
    return table.assign(edge_area=EDGE_AREA).reset_index()


def run(
    meta: pd.DataFrame,
    images: np.ndarray,
    runs: Path,
    out: Path,
    per_group: int = 300,
    shown: int = 4,
) -> pd.DataFrame:
    from lesionlab.evaluate.plots import gradcam_grid

    scored, _, _ = load_cv(runs / ARM, meta)
    first = meta.assign(row=np.arange(len(meta))).sort_values("image_id")
    first = first.drop_duplicates("lesion_id")[["lesion_id", "image_id", "fold", "row"]]
    rows = pick(scored, per_group).merge(first, on="lesion_id", how="left", validate="one_to_one")
    cams = heatmaps(rows, images, runs)
    rows["edge_share"] = [edge_share(c) for c in cams]
    table = summarise(rows)
    out.mkdir(parents=True, exist_ok=True)
    rows.drop(columns="row").to_csv(
        out / "lesions.csv", index=False, float_format="%.6f", lineterminator="\n"
    )
    table.to_csv(out / "edge_share.csv", index=False, float_format="%.4f", lineterminator="\n")
    chosen = rows.groupby("group", sort=False).head(shown).index
    photos = [images[i] for i in rows.loc[chosen, "row"]]
    gradcam_grid(photos, cams[chosen], rows.loc[chosen, "group"].tolist(), out / "gradcam.png")
    return table
