"""Do groups made from photo features alone line up with the diagnoses? See docs/CLUSTER_PLAN.md.

The diagnosis is used only to score finished clusters. Nothing here can classify a lesion, and the
locked ISIC test set is never read.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from lesionlab.config import CLASS_NAMES, CLASSES, SEED
from lesionlab.evaluate.bootstrap import Interval, bootstrap
from lesionlab.evaluate.testlock import Lock, open_test_set

LOCK = Lock("docs/CLUSTER_PLAN.md", "cluster-plan-v", "results/clusters/ledger.jsonl")

# Everything below is fixed by the plan.
K_MAIN, KS = 7, range(2, 11)
DIRECTIONS, RESTARTS, SHUFFLES = 50, 10, 200
MIN_GAP = 0.02
MEASURES = ("ari", "nmi", "silhouette")
OTHER_SEEDS = range(SEED + 1, SEED + 11)
OTHER_COLUMNS = {
    "localization": "body site",
    "sex": "sex",
    "dataset": "image source",
    "dx_type": "diagnosis method",
}
SIGNAL, SOMETHING_ELSE, NO_LINK = (
    "Some diagnosis signal",
    "Clusters follow something else",
    "No clear link",
)


def one_photo_per_lesion(meta: pd.DataFrame) -> np.ndarray:
    """Row positions of the first photo, by image ID, of every real lesion."""
    order = np.argsort(meta["image_id"].to_numpy(), kind="stable")
    first = ~meta["lesion_id"].iloc[order].duplicated().to_numpy()
    return np.sort(order[first])


def load_network(path: Path, n_photos: int) -> np.ndarray:
    """The file written by ``lesionlab features``, refused if it cannot belong to these photos."""
    from lesionlab.retrain.features import WIDTH

    features = np.load(path, mmap_mode="r")
    if features.shape != (n_photos, WIDTH):
        raise ValueError(f"{path.name} is {features.shape}, expected {(n_photos, WIDTH)}")
    if not np.isfinite(features).all():
        raise ValueError(f"{path.name} holds values that are not numbers")
    return features


def colour_features(images: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Mean and standard deviation of red, green and blue in the crop that the network also saw."""
    import torch
    from torchvision.transforms.v2 import CenterCrop

    from lesionlab.data.images import HEIGHT

    crop, out = CenterCrop(HEIGHT), np.empty((len(rows), 6))
    for i, row in enumerate(rows):
        pixels = crop(torch.from_numpy(np.array(images[row])).permute(2, 0, 1)).double() / 255
        out[i, :3] = pixels.mean(dim=(1, 2))
        out[i, 3:] = pixels.std(dim=(1, 2), correction=0)
    return out


def standardise(x: np.ndarray) -> np.ndarray:
    return StandardScaler().fit_transform(np.asarray(x, dtype=np.float64))


def directions(x: np.ndarray, n: int = DIRECTIONS) -> tuple[np.ndarray, np.ndarray]:
    """The photos along the ``n`` strongest directions, and each direction's share of variation."""
    pca = PCA(n, svd_solver="full")
    return pca.fit_transform(standardise(x)), pca.explained_variance_ratio_


def cluster(x: np.ndarray, k: int, seed: int = SEED) -> np.ndarray:
    """k-means labels, renumbered so that 0 is the largest cluster."""
    labels = KMeans(k, n_init=RESTARTS, random_state=seed).fit_predict(x)
    rank = np.empty(k, int)
    rank[np.argsort(-np.bincount(labels, minlength=k), kind="stable")] = np.arange(k)
    return rank[labels]


def match(truth: np.ndarray, clusters: np.ndarray) -> dict[str, float]:
    return {
        "ari": float(adjusted_rand_score(truth, clusters)),
        "nmi": float(normalized_mutual_info_score(truth, clusters)),
    }


def shuffled_95th(truth: np.ndarray, clusters: np.ndarray) -> float:
    """The ARI that only 1 in 20 random orders of the diagnoses would beat."""
    rng = np.random.default_rng(SEED)
    chance = [adjusted_rand_score(rng.permutation(truth), clusters) for _ in range(SHUFFLES)]
    return float(np.percentile(chance, 95))


def ari_of_counts(counts: np.ndarray) -> float:
    """The same ARI as scikit-learn's, from a diagnosis by cluster table. Fast enough to repeat."""

    def pairs(n: np.ndarray) -> float:
        return float((n * (n - 1.0) / 2).sum())

    rows, columns = pairs(counts.sum(axis=1)), pairs(counts.sum(axis=0))
    expected = rows * columns / pairs(counts.sum(keepdims=True))
    return (pairs(counts) - expected) / ((rows + columns) / 2 - expected)


def ari_gap(truth: np.ndarray, network: np.ndarray, colour: np.ndarray) -> Interval:
    """Network ARI minus colour ARI, with the clusters kept as they are."""
    y = np.unique(truth, return_inverse=True)[1]
    cells = [
        (y * (made.max() + 1) + made, (y.max() + 1, made.max() + 1)) for made in (network, colour)
    ]

    def gap(rows: np.ndarray) -> float:
        first, second = (
            ari_of_counts(np.bincount(cell[rows], minlength=shape[0] * shape[1]).reshape(shape))
            for cell, shape in cells
        )
        return first - second

    return bootstrap(gap, y)


def other_seeds(truth: np.ndarray, network: np.ndarray, colour: np.ndarray) -> dict[str, list]:
    """Lowest and highest scores over the other seeds. Reported only."""
    ari = np.array(
        [
            [adjusted_rand_score(truth, cluster(x, K_MAIN, seed)) for x in (network, colour)]
            for seed in OTHER_SEEDS
        ]
    )
    series = {"network": ari[:, 0], "colour": ari[:, 1], "gap": ari[:, 0] - ari[:, 1]}
    return {name: [float(v.min()), float(v.max())] for name, v in series.items()}


def cluster_table(dx: pd.Series, clusters: np.ndarray) -> pd.DataFrame:
    """One row per cluster: how many lesions of each diagnosis, its size and melanoma share."""
    counts = pd.crosstab(np.asarray(clusters) + 1, dx.to_numpy())
    counts = counts.reindex(columns=list(CLASSES), fill_value=0)
    counts.index.name, counts.columns.name = "cluster", None
    size = counts.sum(axis=1)
    return counts.assign(lesions=size, melanoma_share=counts["mel"] / size)


def other_links(lesions: pd.DataFrame, clusters: np.ndarray) -> dict[str, float]:
    """NMI of the clusters with the columns that are not the diagnosis."""
    return {c: match(lesions[c].to_numpy(), clusters)["nmi"] for c in OTHER_COLUMNS}


def inside_each_source(lesions: pd.DataFrame, clusters: np.ndarray) -> dict[str, dict]:
    """The same clusters scored on one image source at a time. Reported only."""
    out = {}
    for source in lesions["dataset"].value_counts().index:
        here = (lesions["dataset"] == source).to_numpy()
        out[source] = {
            "lesions": int(here.sum()),
            **match(lesions["dx"].to_numpy()[here], clusters[here]),
        }
    return out


def verdict(main: dict[str, float], chance: float, gap: Interval, links: dict[str, float]) -> dict:
    """The rules of section 6. Both findings can be true; the second one is then the headline."""
    signal = main["ari"] > chance and gap.estimate >= MIN_GAP and gap.low > 0
    stronger = [c for c, nmi in links.items() if nmi > main["nmi"]]
    headline = SOMETHING_ELSE if stronger else SIGNAL if signal else NO_LINK
    return {"headline": headline, "diagnosis_signal": bool(signal), "stronger_links": stronger}


def analyse(lesions: pd.DataFrame, network: np.ndarray, colour: np.ndarray) -> tuple[dict, dict]:
    """Every measure in the plan, and what the pictures need."""
    if not len(lesions) == len(network) == len(colour):
        raise ValueError("lesions, network features and colour features differ in length")
    dx = lesions["dx"].to_numpy()
    points, share = directions(network)
    inputs = {"network": points, "colour": standardise(colour)}
    by_k, main = [], {}
    for k in KS:
        for name, x in inputs.items():
            labels = cluster(x, k)
            if k == K_MAIN:
                main[name] = labels
            row = {"k": k, "features": name, **match(dx, labels)}
            by_k.append({**row, "silhouette": float(silhouette_score(x, labels))})
    scores = {r["features"]: r for r in by_k if r["k"] == K_MAIN}
    chance = shuffled_95th(dx, main["network"])
    gap, links = ari_gap(dx, **main), other_links(lesions, main["network"])
    table = cluster_table(lesions["dx"], main["network"])
    result = {
        "lesions": len(lesions),
        "melanoma_share": float((dx == "mel").mean()),
        "variation_kept": float(share.sum()),
        "main": scores,
        "shuffled_95th": chance,
        "gap": gap.as_dict(),
        "other_links_nmi": links,
        "verdict": verdict(scores["network"], chance, gap, links),
        "by_k": by_k,
        "clusters": table.reset_index().to_dict("records"),
        "other_seeds": other_seeds(dx, **inputs),
        "inside_each_source": inside_each_source(lesions, main["network"]),
    }
    return result, {"points": points[:, :2], "share": share[:2], "labels": main}


def _num(x: float) -> str:
    return f"{x:.3f}".replace("-0.000", "0.000")


def markdown(r: dict) -> str:
    net, col, gap, v = r["main"]["network"], r["main"]["colour"], r["gap"], r["verdict"]
    names = [OTHER_COLUMNS[c] for c in v["stronger_links"]]
    lines = [
        f"**{v['headline']}**" + (f": {', '.join(names)}." if names else "."),
        "",
        f"{r['lesions']:,} lesions, one photo each, k = {K_MAIN}. Clusters are not diagnoses.",
        "",
        "| Measure | Network | Colour |",
        "|---|---|---|",
        f"| ARI with the diagnosis | {_num(net['ari'])} | {_num(col['ari'])} |",
        f"| NMI with the diagnosis | {_num(net['nmi'])} | {_num(col['nmi'])} |",
        f"| Silhouette | {_num(net['silhouette'])} | {_num(col['silhouette'])} |",
        "",
        "| Rule | Needed | Result |",
        "|---|---|---|",
        f"| ARI against shuffled diagnoses | above {r['shuffled_95th']:.4f} | {net['ari']:.4f} |",
        f"| ARI gap over colour | at least {MIN_GAP:.3f}, interval above zero "
        f"| {gap['estimate']:+.3f} [{gap['low']:+.3f}, {gap['high']:+.3f}] |",
        "",
        "Expected before running: ARI under 0.1, driven by colour, lighting and body site.",
        "",
        "| Network clusters against | NMI |",
        "|---|---|",
        f"| **Diagnosis** | **{_num(net['nmi'])}** |",
        *[
            f"| {OTHER_COLUMNS[c].capitalize()} | {n:.3f} |"
            for c, n in r["other_links_nmi"].items()
        ],
        "",
        "| Cluster | Lesions | Melanoma share | "
        + " | ".join(CLASS_NAMES[c] for c in CLASSES)
        + " |",
        "|---|---|---|" + "---|" * len(CLASSES),
        *[
            f"| {c['cluster']} | {c['lesions']:,} | {c['melanoma_share']:.1%} | "
            + " | ".join(f"{c[d]:,}" for d in CLASSES)
            + " |"
            for c in r["clusters"]
        ],
        "",
        f"Over all lesions, {r['melanoma_share']:.1%} are melanoma.",
        "",
        "Other numbers of clusters, not used to pick a winner:",
        "",
        "| k | Network ARI | Network NMI | Network silhouette "
        "| Colour ARI | Colour NMI | Colour silhouette |",
        "|---|---|---|---|---|---|---|",
    ]
    for k in KS:
        pair = {row["features"]: row for row in r["by_k"] if row["k"] == k}
        cells = [_num(pair[f][m]) for f in ("network", "colour") for m in MEASURES]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    seeds = r["other_seeds"]
    lines += [
        "",
        f"With {len(OTHER_SEEDS)} other seeds at k = {K_MAIN}, lowest to highest: "
        f"network ARI {_num(seeds['network'][0])} to {_num(seeds['network'][1])}, "
        f"colour ARI {_num(seeds['colour'][0])} to {_num(seeds['colour'][1])}, "
        f"gap {seeds['gap'][0]:+.3f} to {seeds['gap'][1]:+.3f}.",
        "",
        "The same network clusters, scored inside one image source at a time:",
        "",
        "| Image source | Lesions | ARI | NMI |",
        "|---|---|---|---|",
        *[
            f"| {s} | {x['lesions']:,} | {_num(x['ari'])} | {_num(x['nmi'])} |"
            for s, x in r["inside_each_source"].items()
        ],
    ]
    return "\n".join(lines) + "\n"


def write(result: dict, pictures: dict, lesions: pd.DataFrame, out: Path) -> None:
    from lesionlab.evaluate.plots import group_panels

    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2) + "\n"
    (out / "metrics.json").write_text(text, encoding="utf-8", newline="\n")
    (out / "tables.md").write_text(markdown(result), encoding="utf-8", newline="\n")
    labels = {name: made + 1 for name, made in pictures["labels"].items()}
    chosen = lesions[["image_id", "lesion_id"]].assign(**labels)
    chosen.to_csv(out / "clusters.csv", index=False, lineterminator="\n")
    axes = [f"Direction {i + 1} ({s:.0%} of variation)" for i, s in enumerate(pictures["share"])]
    group_panels(
        pictures["points"],
        {CLASS_NAMES[c]: (lesions["dx"] == c).to_numpy() for c in CLASSES},
        axes,
        "Where each diagnosis lies, after clustering without it",
        out / "pca_by_diagnosis.png",
    )
    group_panels(
        pictures["points"],
        {f"Cluster {c}": labels["network"] == c for c in range(1, K_MAIN + 1)},
        axes,
        "Where each k-means cluster lies",
        out / "pca_by_cluster.png",
    )


def run(repo: Path, data: Path, meta: pd.DataFrame, reason: str | None = None) -> dict:
    """The one planned run. Inputs are checked first, so a missing file does not use it up."""
    from lesionlab.data.images import open_cache

    network = load_network(data / "cache" / "features_imagenet.npy", len(meta))
    images = open_cache(data / "cache" / "ham_256.npy", meta["image_id"].tolist())
    rows = one_photo_per_lesion(meta)
    lesions = meta.iloc[rows].reset_index(drop=True)
    open_test_set(repo, reason, LOCK)
    result, pictures = analyse(lesions, network[rows], colour_features(images, rows))
    write(result, pictures, lesions, repo / "results" / "clusters")
    return result
