"""Score the locked ISIC 2018 Task 3 test set with the five models of every arm."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lesionlab.config import N_FOLDS
from lesionlab.data.images import TEST_ZIPS, build_cache, eval_transform, index_zips, open_cache
from lesionlab.data.metadata import TEST_FILE, load
from lesionlab.evaluate import report
from lesionlab.evaluate.analysis import ensemble, load_cv, score
from lesionlab.evaluate.testlock import open_test_set
from lesionlab.models.nets import ARMS, build
from lesionlab.train.loop import LOGIT_COLUMNS


@torch.inference_mode()
def _logits(net: torch.nn.Module, images, size: int, device: torch.device) -> torch.Tensor:
    transform, out = eval_transform(size), []
    for start in range(0, len(images), 32):
        batch = torch.from_numpy(images[start : start + 32].copy()).permute(0, 3, 1, 2)
        out.append(net(transform(batch).to(device)).float().cpu())
    return torch.cat(out)


def check_inputs(data: Path, runs: Path, arms: Sequence[str]) -> None:
    """Find missing files before the test set is opened, so a typo cannot use up the one look."""
    needed = [data / "raw" / name for name in (TEST_FILE, *TEST_ZIPS)]
    for arm in arms:
        for k in range(N_FOLDS):
            needed += [runs / arm / f"fold{k}" / f for f in ("model.pt", "logits.csv", "run.json")]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} files missing, e.g. {missing[0]}")


def test_images(data: Path) -> tuple[np.ndarray, list[str]]:
    """The test photos and their names, without their labels."""
    zips = [data / "raw" / z for z in TEST_ZIPS]
    image_ids = sorted(index_zips(zips))
    cache = data / "cache" / "test_256.npy"
    if not cache.exists():
        build_cache(zips, image_ids, cache)
    return open_cache(cache, image_ids), image_ids


def overlapping_images(repo: Path) -> set[str]:
    """Test photos that show a lesion from the training data, found by the duplicate search."""
    pairs = pd.read_csv(repo / "splits" / "duplicate_pairs.csv")
    return set(pairs.loc[pairs["lesion_b"].isna(), "image_b"])


def run(
    repo: Path,
    data: Path,
    runs: Path,
    ham: pd.DataFrame,
    reason: str | None = None,
    arms: Sequence[str] = tuple(ARMS),
    n_resamples: int | None = None,
) -> dict:
    check_inputs(data, runs, arms)
    images, image_ids = test_images(data)  # pixels only, so this may fail without costing the look
    overlap = overlapping_images(repo)
    entry = open_test_set(repo, reason)
    meta = load(data / "raw" / TEST_FILE).set_index("image_id")
    # ISIC_0035068 has a label but no image in the archive, so it cannot be scored.
    dropped = sorted(set(meta.index) - set(image_ids))
    meta = meta.loc[image_ids].reset_index()
    # Drop the whole lesion if any of its photos was seen in training.
    seen = meta["lesion_id"].isin(meta.loc[meta["image_id"].isin(overlap), "lesion_id"])
    excluded = sorted(meta.loc[seen, "lesion_id"].unique())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = repo / "results" / "final_test"
    scored = {}
    for arm in arms:
        _, rules, _ = load_cv(runs / arm, ham)
        parts, saved = [], []
        for k in range(N_FOLDS):
            net = build(arm, download=False).to(device).eval()
            state = torch.load(runs / arm / f"fold{k}" / "model.pt", weights_only=True)
            net.load_state_dict(state)
            logits = _logits(net, images, ARMS[arm].image_size, device).numpy()
            frame = pd.DataFrame(logits, columns=LOGIT_COLUMNS)
            saved.append(frame.assign(image_id=meta["image_id"], fold=k))
            frame = pd.concat([frame, meta[["image_id", "lesion_id", "label"]]], axis=1)
            parts.append(score(arm, frame[~seen], rules[k], meta))
        scored[arm] = ensemble(parts, rules)
        pd.concat(saved).to_csv(out / f"logits_{arm}.csv", index=False, float_format="%.6g")
    extra = {
        "ledger": entry,
        "images_without_file": dropped,
        "lesions_also_in_training": excluded,
    }
    return report.write(scored, out, extra, n_resamples)
