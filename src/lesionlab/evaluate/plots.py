"""Figures for the report. One colour per arm everywhere, readable without colour vision."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_curve

from lesionlab.config import CLASS_NAMES, CLASSES, MEL, TARGET_SPECIFICITY
from lesionlab.evaluate.analysis import Scored
from lesionlab.evaluate.calibration import reliability_bins
from lesionlab.models.nets import ARMS

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
ARM_COLOUR = dict(zip(ARMS, ("#257de0", "#f47230", "#00b894"), strict=True))
GROUP_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#0e3d7e"])


def _style() -> None:
    sns.set_theme(
        style="white",
        rc={
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "text.color": INK,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2,
            "savefig.dpi": 160,
        },
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def dataset_overview(meta: pd.DataFrame, path: Path) -> Path:
    """Images against lesions per diagnosis, and how diagnoses split across image sources."""
    _style()
    order = list(meta["dx"].value_counts().index)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), width_ratios=[1, 1.15])
    counts = pd.DataFrame(
        {
            "images": meta["dx"].value_counts(),
            "lesion IDs": meta.groupby("dx")["lesion_id"].nunique(),
        }
    ).loc[order]
    y = np.arange(len(order))
    series = (("images", "#9dc8f7", -0.2), ("lesion IDs", "#1b64be", 0.2))
    for name, colour, offset in series:
        bars = left.barh(y + offset, counts[name], height=0.36, color=colour, label=name)
        left.bar_label(bars, fmt="{:,.0f}", padding=3, fontsize=8, color=MUTED)
    left.set_yticks(y, [CLASS_NAMES[c] for c in order], color=INK)
    left.invert_yaxis()
    left.set_xlim(0, counts["images"].max() * 1.14)
    left.set_title("Images are not unique lesions")
    left.set_xlabel("Count")
    left.legend(loc="lower right")
    share = pd.crosstab(meta["dataset"], meta["dx"], normalize="index")[order]
    sns.heatmap(
        share,
        ax=right,
        cmap=BLUES,
        vmin=0,
        vmax=1,
        annot=True,
        fmt=".0%",
        annot_kws={"size": 8.5},
        cbar=False,
        linewidths=2,
        linecolor=SURFACE,
    )
    right.set_title("Diagnosis mix differs by image source (shortcut risk)")
    right.set(xlabel="", ylabel="")
    right.tick_params(length=0, labelrotation=0)
    for ax in (left,):
        sns.despine(ax=ax, left=True, bottom=True)
        ax.tick_params(length=0)
    fig.tight_layout()
    return _save(fig, path)


def group_panels(
    points: np.ndarray, groups: dict[str, np.ndarray], axes: list[str], title: str, path: Path
) -> Path:
    """The same cloud of points once per group, with that group coloured and the rest in grey.

    Seven colours in one cloud cannot be told apart, and the largest group would hide the others.
    """
    if len(groups) > len(GROUP_COLOURS):
        raise ValueError(f"at most {len(GROUP_COLOURS)} groups, got {len(groups)}")
    _style()
    columns = 4
    rows = -(-len(groups) // columns)
    fig, grid = plt.subplots(
        rows, columns, figsize=(11, 2.9 * rows), sharex=True, sharey=True, squeeze=False
    )
    for ax in grid.flat[len(groups) :]:
        ax.set_visible(False)
    for ax, colour, (name, mine) in zip(grid.flat, GROUP_COLOURS, groups.items(), strict=False):
        ax.scatter(*points[~mine].T, s=2, color=GRID, linewidths=0, rasterized=True)
        ax.scatter(*points[mine].T, s=5, color=colour, linewidths=0, rasterized=True)
        ax.set_title(f"{name} ({mine.sum():,})", fontsize=10)
        ax.set(xticks=[], yticks=[])
        sns.despine(ax=ax, left=True, bottom=True)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.supxlabel(axes[0], color=MUTED, fontsize=9.5)
    fig.supylabel(axes[1], color=MUTED, fontsize=9.5)
    fig.tight_layout()
    return _save(fig, path)


def recall_by_class(summaries: dict[str, dict], path: Path) -> Path:
    _style()
    present = [c for c in CLASSES if c in next(iter(summaries.values()))["recall_by_class"]]
    order = ["mel", *[c for c in present if c != "mel"]]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    offsets = np.linspace(-0.24, 0.24, len(summaries))
    for offset, (arm, s) in zip(offsets, summaries.items(), strict=True):
        ci = [s["recall_by_class"][c] for c in order]
        x = np.array([c["estimate"] for c in ci])
        error = np.abs(np.array([[c["low"], c["high"]] for c in ci]).T - x)
        ax.errorbar(
            x,
            np.arange(len(order)) + offset,
            xerr=error,
            fmt="o",
            ms=7,
            lw=1.6,
            color=ARM_COLOUR[arm],
            mec=SURFACE,
            mew=1,
            label=ARMS[arm].title,
        )
    ax.set_yticks(range(len(order)), [CLASS_NAMES[c] for c in order], color=INK)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Recall per lesion, 95% interval")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.grid(axis="x")
    ax.tick_params(length=0)
    ax.set_title("How many lesions of each type were found")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=len(summaries))
    sns.despine(ax=ax, left=True, bottom=True)
    return _save(fig, path)


def confusion_matrices(summaries: dict[str, dict], path: Path) -> Path:
    _style()
    fig, axes = plt.subplots(
        1, len(summaries), figsize=(4.7 * len(summaries), 4.4), squeeze=False, sharey=True
    )
    for ax, (arm, s) in zip(axes[0], summaries.items(), strict=True):
        counts = np.array(s["confusion"], dtype=float)
        rate = counts / np.maximum(counts.sum(1, keepdims=True), 1)
        sns.heatmap(
            rate,
            ax=ax,
            cmap=BLUES,
            vmin=0,
            vmax=1,
            annot=True,
            fmt=".0%",
            annot_kws={"size": 8},
            cbar=False,
            linewidths=2,
            linecolor=SURFACE,
            xticklabels=CLASSES,
            yticklabels=[f"{c} ({int(n)})" for c, n in zip(CLASSES, counts.sum(1), strict=True)],
        )
        ax.set(title=ARMS[arm].title, xlabel="Predicted")
        ax.tick_params(length=0, labelrotation=0)
    axes[0][0].set_ylabel("True diagnosis (lesions)")
    fig.tight_layout()
    return _save(fig, path)


def calibration_curves(scored: dict[str, Scored], path: Path) -> Path:
    _style()
    fig, axes = plt.subplots(
        1, len(scored), figsize=(3.7 * len(scored), 3.9), squeeze=False, sharey=True, sharex=True
    )
    for ax, (arm, s) in zip(axes[0], scored.items(), strict=True):
        outcome = (s.y == MEL).astype(float)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1.2, ls=(0, (6, 4)), label="perfect")
        for name, p, filled in (
            ("before", s.prob_uncalibrated, False),
            ("after", s.prob, True),
        ):
            bins = reliability_bins(p[:, MEL], outcome)
            colour = ARM_COLOUR[arm] if filled else "#a8a8a8"
            ax.plot(bins[:, 0], bins[:, 1], "o-", ms=6, color=colour, mec=SURFACE, label=name)
        ax.set(title=ARMS[arm].title, xlabel="Predicted melanoma risk", xlim=(0, 1), ylim=(0, 1))
        ax.grid()
        ax.set_aspect("equal")
        ax.tick_params(length=0)
        ax.legend(loc="upper left")
        sns.despine(ax=ax, left=True, bottom=True)
    axes[0][0].set_ylabel("Share that were melanoma")
    fig.tight_layout()
    return _save(fig, path)


def melanoma_roc(scored: dict[str, Scored], path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(5.4, 5))
    for arm, s in scored.items():
        fpr, tpr, _ = roc_curve(s.y == MEL, s.prob[:, MEL])
        ax.plot(fpr, tpr, color=ARM_COLOUR[arm], label=ARMS[arm].title)
        flagged, mel = s.flagged, s.y == MEL
        ax.plot(
            flagged[~mel].mean(),
            flagged[mel].mean(),
            "o",
            ms=9,
            color=ARM_COLOUR[arm],
            mec=SURFACE,
            mew=2,
        )
    ax.axvline(1 - TARGET_SPECIFICITY, color=MUTED, lw=1.2, ls=(0, (6, 4)))
    ax.text(
        1 - TARGET_SPECIFICITY + 0.015,
        0.03,
        f"planned false-alarm rate {1 - TARGET_SPECIFICITY:.0%}",
        fontsize=8.5,
        color=MUTED,
    )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="False alarms (share of non-melanoma lesions)",
        ylabel="Melanomas found",
        title="Melanomas found against false alarms",
    )
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.grid()
    ax.tick_params(length=0)
    ax.legend(loc="lower right")
    sns.despine(ax=ax, left=True, bottom=True)
    return _save(fig, path)


def gradcam_grid(photos: list[np.ndarray], cams: np.ndarray, groups: list[str], path: Path) -> Path:
    """One row per group. Each photo sits next to itself, dimmed where the network did not look."""
    _style()
    names = list(dict.fromkeys(groups))
    columns = max(groups.count(n) for n in names)
    fig, axes = plt.subplots(
        len(names),
        2 * columns,
        figsize=(1.55 * 2 * columns, 1.75 * len(names)),
        squeeze=False,
        gridspec_kw={"wspace": 0.04, "hspace": 0.28},
    )
    for ax in axes.flat:
        ax.axis("off")
    for r, name in enumerate(names):
        for c, i in enumerate(i for i, g in enumerate(groups) if g == name):
            height, width = photos[i].shape[:2]
            left = (width - height) // 2  # the same centre square the network sees
            photo = photos[i][:, left : left + height] / 255
            cam = np.kron(cams[i], np.ones((8, 8)))  # enlarge, then sample at the photo's size
            at = (np.arange(height) * cam.shape[0] // height).astype(int)
            light = 0.15 + 0.85 * cam[np.ix_(at, at)][..., None]
            axes[r, 2 * c].imshow(photo)
            axes[r, 2 * c + 1].imshow(photo * light)
        axes[r, 0].set_title(name, fontsize=11)
    return _save(fig, path)


def found_by_search(summary: dict, path: Path) -> Path:
    """For each type of question, how often every needed passage was among the five."""
    _style()
    kinds = {
        "found_one": "Answer is in\none passage",
        "found_two": "Asks for two things\nand names both",
        "found_chain": "Chain: the first leads\nto the second",
    }
    names = {"plain": "Plain", "words": "Words", "graph": "Graph (Neo4j)"}
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for n, (search, label) in enumerate(names.items()):
        counts = [summary[search][k] for k in kinds]
        share = [100 * yes / out_of for yes, out_of in counts]
        at = np.arange(len(kinds)) + (n - 1) * 0.25
        bars = ax.bar(at, share, width=0.23, color=list(ARM_COLOUR.values())[n], label=label)
        numbers = ax.bar_label(bars, [yes for yes, _ in counts], padding=3, fontsize=9, color=INK)
        for number in numbers:  # so that no grid line runs through a number
            number.set_bbox({"facecolor": SURFACE, "edgecolor": "none", "pad": 0.6})
    out_of = {summary["plain"][k][1] for k in kinds}
    ax.set_xticks(range(len(kinds)), kinds.values())
    ax.set(
        ylim=(0, 108), yticks=range(0, 101, 25), ylabel="Questions with every needed passage (%)"
    )
    ax.set_title(f"Number above each bar: questions out of {out_of.pop()}", pad=28)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    sns.despine(ax=ax, left=True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, borderaxespad=0)
    return _save(fig, path)
