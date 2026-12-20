"""Compare one training job run in two places: speed, and whether the answers agree."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from lesionlab.evaluate.analysis import fit_rule, score, summarise


def _read(folder: Path, meta: pd.DataFrame):
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    info = meta[["image_id", "lesion_id", "label"]]
    frame = pd.read_csv(folder / "logits.csv").merge(info, on="image_id", validate="one_to_one")
    rule = fit_rule(frame[frame["part"] == "val"], np.array(run["class_weights"]))
    return run, score(run["arm"], frame[frame["part"] == "test"], rule, meta)


def compare(first: Path, second: Path, meta: pd.DataFrame, n_resamples: int = 200) -> dict:
    """``first`` and ``second`` hold run.json, history.csv and logits.csv for the same fold."""
    out, scored = {}, []
    for name, folder in (("first", first), ("second", second)):
        run, s = _read(folder, meta)
        seconds = pd.read_csv(folder / "history.csv")["seconds"]
        result = summarise(s, n_resamples)
        photos = pd.read_csv(folder / "logits.csv", usecols=["part", "image_id"])
        tuned_on = set(photos.loc[photos["part"] == "val", "image_id"])
        scored.append((run, s, tuned_on))
        out[name] = {
            "device": run["device"],
            "torch": run["torch"],
            "code": run["code"],
            "epochs": len(seconds),
            "training_minutes": round(float(seconds.sum()) / 60, 1),
            "seconds_per_epoch": round(float(seconds.mean()), 1),
            "chosen_lr": run["chosen_lr"],
            "best_epoch": run["best_epoch"],
            "melanoma_auroc": round(float(result["melanoma_ranking"]["auroc"]), 4),
            "balanced_accuracy": round(float(result["balanced_accuracy"]["estimate"]), 4),
            "melanomas_missed": int(result["melanomas_missed"]),
        }
    (run_a, a, photos_a), (run_b, b, photos_b) = scored
    for key in ("arm", "fold", "seed", "recipe"):
        if run_a[key] != run_b[key]:
            raise ValueError(f"not the same job: {key} differs")
    if list(a.lesions["lesion_id"]) != list(b.lesions["lesion_id"]):
        raise ValueError("not the same job: different lesions were scored")
    out["tuning_photos"] = {
        "first": len(photos_a),
        "second": len(photos_b),
        "in_both": len(photos_a & photos_b),
    }
    out["lesions"] = len(a.pred)
    out["same_diagnosis"] = round(float((a.pred == b.pred).mean()), 4)
    out["speed_second_over_first"] = round(
        out["first"]["seconds_per_epoch"] / out["second"]["seconds_per_epoch"], 3
    )
    return out
