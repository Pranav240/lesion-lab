"""Build the cross-validation report, and the one-time test report, from saved logits."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from lesionlab.config import CLASS_NAMES, CLASSES
from lesionlab.evaluate import plots
from lesionlab.evaluate.analysis import Scored, compare, summarise
from lesionlab.models.nets import ARMS

# (first, second): difference is first minus second. The first pair is the primary question.
COMPARISONS = (
    ("resnet18_imagenet", "baseline_cnn"),
    ("resnet18_imagenet", "resnet18_scratch"),
    ("resnet18_scratch", "baseline_cnn"),
)


def pct(ci: dict[str, float]) -> str:
    return f"{ci['estimate']:.1%} [{ci['low']:.1%}, {ci['high']:.1%}]"


def points(ci: dict[str, float]) -> str:
    """A difference between two percentages, in percentage points."""
    e, lo, hi = (100 * ci[k] for k in ("estimate", "low", "high"))
    return f"{e:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def markdown(summaries: dict[str, dict], comparisons: list[dict]) -> str:
    first = next(iter(summaries.values()))
    lines = [
        f"{first['lesions']:,} lesions, {first['melanoma_lesions']} of them melanoma. "
        "Brackets are 95% intervals from resampling lesions.",
        "",
        "| Model | Melanomas found | Specificity | Missed | False alarms "
        "| Balanced accuracy | Accuracy |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, s in summaries.items():
        lines.append(
            f"| {ARMS[arm].title} | {pct(s['melanoma_recall_at_cutoff'])} "
            f"| {pct(s['specificity_at_cutoff'])} | {s['melanomas_missed']} "
            f"| {s['false_alarms']} | {pct(s['balanced_accuracy'])} | {s['accuracy']:.1%} |"
        )
    lines += ["", "Recall for each diagnosis, using the most likely class:", ""]
    lines.append("| Diagnosis | Lesions | " + " | ".join(ARMS[a].title for a in summaries) + " |")
    lines.append("|---|---|" + "---|" * len(summaries))
    sizes = {row["class"]: row["lesions"] for row in first["per_class"]}
    for c in CLASSES:
        if c in first["recall_by_class"]:
            cells = " | ".join(pct(s["recall_by_class"][c]) for s in summaries.values())
            lines.append(f"| {CLASS_NAMES[c]} | {sizes[c]} | {cells} |")
    lines += ["", "Differences in percentage points, same lesions:", ""]
    lines += [
        "| Comparison | Melanomas found | Specificity | Balanced accuracy |",
        "|---|---|---|---|",
    ]
    for d in comparisons:
        lines.append(
            f"| {ARMS[d['first']].title} minus {ARMS[d['second']].title} "
            f"| {points(d['melanoma_recall_at_cutoff'])} | {points(d['specificity_at_cutoff'])} "
            f"| {points(d['balanced_accuracy'])} |"
        )
    return "\n".join(lines) + "\n"


def write(
    scored: dict[str, Scored], out: Path, extra: dict, n_resamples: int | None = None
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    summaries = {arm: summarise(s, n_resamples) for arm, s in scored.items()}
    comparisons = [
        compare(scored[a], scored[b], n_resamples)
        for a, b in COMPARISONS
        if a in scored and b in scored
    ]
    result = {**extra, "arms": summaries, "comparisons": comparisons}
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "tables.md").write_text(markdown(summaries, comparisons), encoding="utf-8")
    pd.concat(pd.DataFrame(s["slices"]).assign(arm=a) for a, s in summaries.items()).to_csv(
        out / "slices.csv", index=False, float_format="%.4f"
    )
    plots.recall_by_class(summaries, out / "recall_by_class.png")
    plots.confusion_matrices(summaries, out / "confusion.png")
    plots.calibration_curves(scored, out / "calibration.png")
    plots.melanoma_roc(scored, out / "melanoma_roc.png")
    return result
