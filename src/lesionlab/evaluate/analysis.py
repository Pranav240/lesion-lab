"""Turn saved logits into the metrics defined in docs/EVAL_PLAN.md.

Everything is recomputed from the logit files, so any number in the README can be checked on a
laptop without a GPU.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from lesionlab.config import CLASSES, MEL, N_FOLDS, TARGET_SPECIFICITY
from lesionlab.evaluate.bootstrap import Interval, bootstrap
from lesionlab.evaluate.calibration import brier, calibrated_prob, ece, fit_temperature, unweight
from lesionlab.evaluate.metrics import (
    balanced_accuracy,
    confusion,
    cutoff_at_specificity,
    melanoma_ranking,
    per_class_table,
    recall_specificity,
    to_lesions,
)
from lesionlab.train.loop import LOGIT_COLUMNS


@dataclass(frozen=True)
class FoldRule:
    """Everything learned on inner validation that is then applied, unchanged, to new lesions."""

    class_weights: np.ndarray
    temperature: float
    cutoff: float


@dataclass(frozen=True)
class Scored:
    """One row per lesion, sorted by lesion_id."""

    arm: str
    lesions: pd.DataFrame  # lesion_id, label, dataset, dx_type, sex, age, flagged
    prob: np.ndarray  # calibrated probabilities, used for risk and the melanoma cutoff
    prob_uncalibrated: np.ndarray  # class weighting not undone, temperature 1
    pred: np.ndarray  # 7-class decision from the weighted model

    @property
    def y(self) -> np.ndarray:
        return self.lesions["label"].to_numpy()

    @property
    def flagged(self) -> np.ndarray:
        return self.lesions["flagged"].to_numpy()

    def subset(self, keep: np.ndarray) -> Scored:
        return Scored(
            self.arm,
            self.lesions[keep].reset_index(drop=True),
            self.prob[keep],
            self.prob_uncalibrated[keep],
            self.pred[keep],
        )


def fit_rule(val: pd.DataFrame, class_weights: np.ndarray) -> FoldRule:
    """``val`` holds the inner-validation logits with label and lesion_id columns."""
    logits, y = val[LOGIT_COLUMNS].to_numpy(), val["label"].to_numpy()
    temperature = fit_temperature(unweight(logits, class_weights), y)
    prob = calibrated_prob(logits, class_weights, temperature)
    lesions = to_lesions(val["lesion_id"].to_numpy(), y, prob)
    cutoff = cutoff_at_specificity(lesions.prob[:, MEL], lesions.y == MEL)
    return FoldRule(class_weights, temperature, cutoff)


def _describe(meta: pd.DataFrame, lesion_ids: np.ndarray) -> pd.DataFrame:
    columns = ["lesion_id", "label", "dataset", "dx_type", "sex", "age"]
    return meta[columns].drop_duplicates("lesion_id").set_index("lesion_id").loc[lesion_ids]


def score(arm: str, frame: pd.DataFrame, rule: FoldRule, meta: pd.DataFrame) -> Scored:
    """Apply one fold's rule to new images and average them per lesion."""
    logits = frame[LOGIT_COLUMNS].to_numpy()
    ids, y = frame["lesion_id"].to_numpy(), frame["label"].to_numpy()
    good = to_lesions(ids, y, calibrated_prob(logits, rule.class_weights, rule.temperature))
    raw = to_lesions(ids, y, softmax(logits, axis=1))
    lesions = _describe(meta, good.lesion_id).reset_index()
    lesions["flagged"] = good.prob[:, MEL] > rule.cutoff
    return Scored(arm, lesions, good.prob, raw.prob, raw.prob.argmax(1))


def load_cv(arm_dir: Path, meta: pd.DataFrame) -> tuple[Scored, list[FoldRule], list[Scored]]:
    """Pool the five outer folds. Each lesion is scored by the one model that never saw it."""
    info = meta[["image_id", "lesion_id", "label", "fold"]]
    rules, folds = [], []
    for k in range(N_FOLDS):
        run = json.loads((arm_dir / f"fold{k}" / "run.json").read_text(encoding="utf-8"))
        logits = pd.read_csv(arm_dir / f"fold{k}" / "logits.csv").drop(columns="fold")
        frame = logits.merge(info, on="image_id", how="left", validate="one_to_one")
        test, val = frame[frame["part"] == "test"], frame[frame["part"] == "val"]
        if set(test["image_id"]) != set(info.loc[info["fold"] == k, "image_id"]):
            raise ValueError(f"fold {k}: saved predictions do not match the committed split")
        if set(test["lesion_id"]) & set(val["lesion_id"]):
            raise ValueError(f"fold {k}: a lesion is in both validation and test")
        rules.append(fit_rule(val, np.array(run["class_weights"])))
        folds.append(score(arm_dir.name, test, rules[-1], meta))
    return pool(folds), rules, folds


def pool(parts: list[Scored]) -> Scored:
    lesions = pd.concat([p.lesions for p in parts], ignore_index=True)
    order = np.argsort(lesions["lesion_id"].to_numpy(), kind="stable")
    if lesions["lesion_id"].duplicated().any():
        raise ValueError("a lesion was scored in two folds")
    return Scored(
        parts[0].arm,
        lesions.iloc[order].reset_index(drop=True),
        np.concatenate([p.prob for p in parts])[order],
        np.concatenate([p.prob_uncalibrated for p in parts])[order],
        np.concatenate([p.pred for p in parts])[order],
    )


def ensemble(parts: list[Scored], rules: list[FoldRule]) -> Scored:
    """Average five models on the same lesions; the cutoff is the mean of their cutoffs."""
    prob = np.mean([p.prob for p in parts], axis=0)
    raw = np.mean([p.prob_uncalibrated for p in parts], axis=0)
    lesions = parts[0].lesions.copy()
    lesions["flagged"] = prob[:, MEL] > np.mean([r.cutoff for r in rules])
    return Scored(parts[0].arm, lesions, prob, raw, raw.argmax(1))


def summarise(s: Scored, n_resamples: int | None = None) -> dict:
    """Every pre-registered number for one arm."""
    kw = {} if n_resamples is None else {"n_resamples": n_resamples}
    y, mel = s.y, s.y == MEL

    def interval(fn) -> dict[str, float]:
        return bootstrap(fn, y, **kw).as_dict()

    table = per_class_table(y, s.prob_uncalibrated)
    recalls = {
        c: interval(lambda i, k=k: (s.pred[i][y[i] == k] == k).mean())
        for k, c in enumerate(CLASSES)
        if (y == k).any()
    }
    return {
        "arm": s.arm,
        "lesions": len(y),
        "melanoma_lesions": int(mel.sum()),
        "target_specificity": TARGET_SPECIFICITY,
        "melanoma_recall_at_cutoff": interval(lambda i: s.flagged[i][mel[i]].mean()),
        "specificity_at_cutoff": interval(lambda i: (~s.flagged[i][~mel[i]]).mean()),
        "melanomas_missed": int((mel & ~s.flagged).sum()),
        "false_alarms": int((~mel & s.flagged).sum()),
        "balanced_accuracy": interval(lambda i: balanced_accuracy(y[i], s.pred[i])),
        "accuracy": float((s.pred == y).mean()),
        "recall_by_class": recalls,
        "per_class": table.to_dict(orient="records"),
        "melanoma_ranking": melanoma_ranking(y, s.prob),
        "confusion": confusion(y, s.pred).tolist(),
        "calibration": {
            name: {
                "melanoma_ece": ece(p[:, MEL], mel.astype(float)),
                "brier": brier(p, y),
            }
            for name, p in (("before", s.prob_uncalibrated), ("after", s.prob))
        },
        "slices": slices(s),
    }


def fold_row(k: int, s: Scored, rule: FoldRule) -> dict:
    """One outer fold on its own, to show how much results move between training runs."""
    mel = s.y == MEL
    recall, specificity = recall_specificity(s.flagged, mel)
    return {
        "arm": s.arm,
        "fold": k,
        "melanomas": int(mel.sum()),
        "melanoma_recall_at_cutoff": recall,
        "specificity_at_cutoff": specificity,
        "melanoma_auroc": melanoma_ranking(s.y, s.prob)["auroc"],
        "balanced_accuracy": balanced_accuracy(s.y, s.pred),
        "temperature": rule.temperature,
        "cutoff": rule.cutoff,
    }


def slices(s: Scored) -> list[dict]:
    """Where the model works less well. Small groups are listed with their size, not hidden."""
    d = s.lesions
    groups: list[tuple[str, np.ndarray]] = [
        ("without vidir_molemax", (d["dataset"] != "vidir_molemax").to_numpy()),
        ("histopathology only", (d["dx_type"] == "histo").to_numpy()),
        ("age under 50", (d["age"] < 50).to_numpy()),
        ("age 50 and over", (d["age"] >= 50).to_numpy()),
    ]
    groups += [(f"sex: {v}", (d["sex"] == v).to_numpy()) for v in ("female", "male")]
    sources = sorted(d["dataset"].unique())
    groups += [(f"source: {v}", (d["dataset"] == v).to_numpy()) for v in sources]
    rows = []
    for name, keep in groups:
        part = s.subset(keep)
        mel = part.y == MEL
        row = {"slice": name, "lesions": len(mel), "melanomas": int(mel.sum())}
        if mel.any() and (~mel).any():
            recall, specificity = recall_specificity(part.flagged, mel)
            ranking = melanoma_ranking(part.y, part.prob)
            row |= {"recall": recall, "specificity": specificity, "auroc": ranking["auroc"]}
        rows.append(row)
    return rows


def compare(better: Scored, worse: Scored, n_resamples: int | None = None) -> dict:
    """Paired difference (first minus second) on the same lesions."""
    if better.lesions["lesion_id"].tolist() != worse.lesions["lesion_id"].tolist():
        raise ValueError("the two arms were scored on different lesions")
    kw = {} if n_resamples is None else {"n_resamples": n_resamples}
    y, mel = better.y, better.y == MEL

    def difference(fn) -> dict:
        ci: Interval = bootstrap(lambda i: fn(better, i) - fn(worse, i), y, **kw)
        return ci.as_dict() | {"excludes_zero": ci.excludes_zero()}

    return {
        "first": better.arm,
        "second": worse.arm,
        "melanoma_recall_at_cutoff": difference(lambda s, i: s.flagged[i][mel[i]].mean()),
        "specificity_at_cutoff": difference(lambda s, i: (~s.flagged[i][~mel[i]]).mean()),
        "balanced_accuracy": difference(lambda s, i: balanced_accuracy(y[i], s.pred[i])),
    }
