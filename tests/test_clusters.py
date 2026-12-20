"""Clusters of photo features, on made-up data where the right answer is known."""

import json
import subprocess

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

from lesionlab.config import CLASSES, REPO_ROOT
from lesionlab.evaluate import clusters as cl
from lesionlab.evaluate.bootstrap import Interval
from lesionlab.evaluate.testlock import TestSetLocked

N = 420


def world(n: int = N, spread: float = 1.0, seed: int = 0):
    """Lesions whose network features form one cloud per diagnosis. Colour is only noise."""
    network, y = make_blobs(
        n, n_features=60, centers=7, cluster_std=spread, center_box=(-8, 8), random_state=seed
    )
    rng = np.random.default_rng(seed)
    lesions = pd.DataFrame(
        {
            "image_id": [f"ISIC_{i:04d}" for i in range(n)],
            "lesion_id": [f"L{i:04d}" for i in range(n)],
            "dx": np.array(CLASSES)[y],
            "localization": rng.choice(["back", "face", "foot"], n),
            "sex": rng.choice(["female", "male"], n),
            "dataset": rng.choice(["camera a", "camera b"], n),
            "dx_type": rng.choice(["histo", "follow_up"], n),
        }
    )
    return lesions, network, rng.normal(size=(n, 6))


@pytest.fixture(scope="module")
def separate():
    lesions, network, colour = world()
    return lesions, *cl.analyse(lesions, network, colour)


def test_the_settings_are_the_ones_in_the_plan():
    assert (cl.K_MAIN, list(cl.KS)) == (7, [2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert (cl.DIRECTIONS, cl.RESTARTS, cl.SHUFFLES, cl.MIN_GAP) == (50, 10, 200, 0.02)
    assert (cl.SEED, list(cl.OTHER_SEEDS)) == (20261216, list(range(20261217, 20261227)))


def test_one_photo_per_lesion_is_the_first_by_image_id():
    meta = pd.DataFrame(
        {
            "image_id": ["ISIC_5", "ISIC_2", "ISIC_4", "ISIC_1", "ISIC_3"],
            "lesion_id": ["a", "b", "a", "b", "c"],
        }
    )
    rows = cl.one_photo_per_lesion(meta)
    assert meta.iloc[rows]["image_id"].tolist() == ["ISIC_4", "ISIC_1", "ISIC_3"]
    assert meta.iloc[rows]["lesion_id"].is_unique


def test_separate_clouds_are_found(separate):
    _, result, _ = separate
    assert result["main"]["network"]["ari"] > 0.95
    assert result["main"]["network"]["nmi"] > 0.95
    assert abs(result["main"]["colour"]["ari"]) < 0.03
    assert result["gap"]["low"] > 0.9
    assert result["verdict"] == {
        "headline": cl.SIGNAL,
        "diagnosis_signal": True,
        "stronger_links": [],
    }


def test_random_diagnoses_score_about_zero():
    lesions, network, colour = world()
    lesions["dx"] = np.random.default_rng(3).permutation(lesions["dx"])
    result, _ = cl.analyse(lesions, network, colour)
    assert abs(result["main"]["network"]["ari"]) < 0.02
    assert not result["verdict"]["diagnosis_signal"]


def test_the_same_seed_gives_the_same_result(separate):
    _, result, pictures = separate
    again, labels = cl.analyse(*world())
    assert again == result
    for name in ("network", "colour"):
        np.testing.assert_array_equal(labels["labels"][name], pictures["labels"][name])


def test_shuffled_diagnoses_stay_near_zero_and_repeat():
    lesions, network, _ = world()
    dx, labels = lesions["dx"].to_numpy(), cl.cluster(network, 7)
    chance = cl.shuffled_95th(dx, labels)
    assert 0 < chance < 0.03 < cl.match(dx, labels)["ari"]
    assert chance == cl.shuffled_95th(dx, labels)


def test_the_fast_ari_is_the_usual_one():
    rng = np.random.default_rng(1)
    for k in (2, 7, 10):
        truth = rng.choice(7, 900, p=[0.72, 0.1, 0.08, 0.04, 0.03, 0.02, 0.01])
        network = np.where(rng.random(900) < 0.4, truth % k, rng.integers(0, k, 900))
        colour = rng.integers(0, k, 900)
        a, b = cl.match(truth, network)["ari"], cl.match(truth, colour)["ari"]
        table = pd.crosstab(truth, network).to_numpy()
        assert cl.ari_of_counts(table) == pytest.approx(a, abs=1e-12)
        assert cl.ari_gap(truth, network, colour).estimate == pytest.approx(a - b, abs=1e-12)


def test_a_column_that_the_clusters_follow_stands_out():
    lesions, network, colour = world()
    lesions["dataset"] = lesions["dx"].map(lambda d: f"camera {d}")  # the clouds are cameras
    lesions["dx"] = np.random.default_rng(4).permutation(lesions["dx"])  # and not diagnoses
    result, _ = cl.analyse(lesions, network, colour)
    assert result["other_links_nmi"]["dataset"] > 0.95
    assert result["other_links_nmi"]["sex"] < 0.05
    assert result["verdict"]["headline"] == cl.SOMETHING_ELSE
    assert "dataset" in result["verdict"]["stronger_links"]
    inside = result["inside_each_source"].values()
    assert sum(s["lesions"] for s in inside) == N


def test_the_rules_need_every_part():
    good, links = {"ari": 0.10, "nmi": 0.20}, {"sex": 0.01, "dataset": 0.20}
    gap = Interval(0.02, 0.01, 0.03)
    assert cl.verdict(good, 0.001, gap, links)["headline"] == cl.SIGNAL
    for ari, chance, weak in (
        (0.10, 0.10, gap),  # no better than shuffled
        (0.10, 0.001, Interval(0.019, 0.01, 0.03)),  # gap too small
        (0.10, 0.001, Interval(0.05, 0.0, 0.10)),  # gap may be zero
    ):
        made = cl.verdict({"ari": ari, "nmi": 0.20}, chance, weak, links)
        assert (made["headline"], made["diagnosis_signal"]) == (cl.NO_LINK, False)
    both = cl.verdict(good, 0.001, gap, {"sex": 0.01, "dataset": 0.21})
    assert both == {
        "headline": cl.SOMETHING_ELSE,
        "diagnosis_signal": True,
        "stronger_links": ["dataset"],
    }


def test_the_cluster_table_counts_every_lesion_once():
    dx = pd.Series(["mel", "nv", "nv", "mel", "bcc", "nv"])
    table = cl.cluster_table(dx, np.array([0, 0, 0, 1, 1, 0]))
    assert table["lesions"].tolist() == [4, 2]
    assert table["melanoma_share"].tolist() == [0.25, 0.5]
    assert table.loc[1, ["nv", "mel", "df"]].tolist() == [3, 1, 0]


def test_clusters_are_numbered_from_the_largest():
    x = np.r_[np.zeros(3), np.full(9, 50.0), np.full(5, 99.0)][:, None]
    labels = cl.cluster(x + np.random.default_rng(0).normal(0, 0.1, x.shape), 3)
    assert np.bincount(labels).tolist() == [9, 5, 3]


def test_colour_numbers_come_from_the_centre_crop():
    photo = np.zeros((1, 256, 341, 3), np.uint8)
    photo[..., :30, 0] = photo[..., -30:, 0] = 255  # red only outside the crop
    photo[0, :, :, 1] = 51
    photo[0, :128, :, 2] = 255  # the upper half is blue
    made = cl.colour_features(photo, np.array([0]))
    np.testing.assert_allclose(made, [[0, 0.2, 0.5, 0, 0, 0.5]], atol=1e-12)


@pytest.mark.parametrize("shape", [(5, 256), (4, 512), (512,)])
def test_features_of_the_wrong_size_are_refused(tmp_path, shape):
    np.save(tmp_path / "f.npy", np.zeros(shape, np.float32))
    with pytest.raises(ValueError, match="expected"):
        cl.load_network(tmp_path / "f.npy", 5)


def test_broken_features_are_refused(tmp_path):
    values = np.zeros((5, 512), np.float32)
    values[2, 7] = np.nan
    np.save(tmp_path / "f.npy", values)
    with pytest.raises(ValueError, match="not numbers"):
        cl.load_network(tmp_path / "f.npy", 5)


def test_inputs_of_different_length_are_refused():
    lesions, network, colour = world()
    with pytest.raises(ValueError, match="length"):
        cl.analyse(lesions, network[:-1], colour)


@pytest.fixture
def project(tmp_path):
    """A small repo with a tagged plan, and data outside it: 70 lesions with two photos each."""
    repo, cache = tmp_path / "repo", tmp_path / "data" / "cache"
    cache.mkdir(parents=True)
    lesions, blobs, _ = world(70)
    meta = pd.concat([lesions, lesions], ignore_index=True)
    meta["image_id"] = [f"ISIC_{i:04d}" for i in range(140)]
    features = np.zeros((140, 512), np.float32)
    features[:, :60] = np.concatenate([blobs, blobs])
    np.save(cache / "features_imagenet.npy", features)
    photos = np.random.default_rng(0).integers(0, 256, (140, 1, 1, 3), np.uint8)
    np.save(cache / "ham_256.npy", np.broadcast_to(photos, (140, 256, 341, 3)))
    meta[["image_id"]].to_csv(cache / "ham_256.ids.csv", index=False)
    plan = repo / cl.LOCK.plan
    plan.parent.mkdir(parents=True)
    plan.write_text("Status: APPROVED\n", encoding="utf-8")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "plan")
    return repo, tmp_path / "data", meta


def git(repo, *args):
    who = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", *who, *args], cwd=repo, check=True, capture_output=True)


def test_the_command_runs_once_and_writes_everything(project):
    repo, data, meta = project
    with pytest.raises(TestSetLocked, match="has no"):
        cl.run(repo, data, meta)
    git(repo, "tag", f"{cl.LOCK.tag}1")

    # A missing file is noticed before the one run is used up.
    (data / "cache" / "ham_256.npy").rename(data / "away.npy")
    with pytest.raises(FileNotFoundError):
        cl.run(repo, data, meta)
    assert not (repo / cl.LOCK.ledger).exists()
    (data / "away.npy").rename(data / "cache" / "ham_256.npy")

    result = cl.run(repo, data, meta)
    out = repo / "results" / "clusters"
    assert json.loads((out / "metrics.json").read_text(encoding="utf-8")) == result
    assert result["lesions"] == 70 and result["main"]["network"]["ari"] > 0.95
    assert cl.SIGNAL in (out / "tables.md").read_text(encoding="utf-8")
    chosen = pd.read_csv(out / "clusters.csv")
    assert chosen["image_id"].tolist() == meta["image_id"][:70].tolist()
    assert chosen["network"].between(1, 7).all()
    for name in ("pca_by_diagnosis.png", "pca_by_cluster.png"):
        assert (out / name).stat().st_size > 10_000

    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "results")
    with pytest.raises(TestSetLocked, match="already opened"):
        cl.run(repo, data, meta)


def test_the_published_result_follows_from_the_saved_files():
    out = REPO_ROOT / "results" / "clusters"
    saved = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    ledger = (REPO_ROOT / cl.LOCK.ledger).read_text(encoding="utf-8").splitlines()
    assert len(ledger) == 1 and json.loads(ledger[0])["plan"] == "cluster-plan-v1"
    assert (out / "tables.md").read_text(encoding="utf-8") == cl.markdown(saved)

    # The diagnosis by cluster table is enough to work out the main scores again.
    counts = pd.DataFrame(saved["clusters"]).set_index("cluster")
    cells = counts[list(CLASSES)].stack()
    made, dx = (np.repeat(cells.index.get_level_values(i), cells) for i in (0, 1))
    again = cl.match(np.asarray(dx), np.asarray(made))
    assert again == pytest.approx({m: saved["main"]["network"][m] for m in ("ari", "nmi")})
    chosen = pd.read_csv(out / "clusters.csv")
    assert len(chosen) == chosen["lesion_id"].nunique() == saved["lesions"] == 7387
    assert chosen["network"].value_counts().to_dict() == counts["lesions"].to_dict()
    assert saved["verdict"] == cl.verdict(
        again, saved["shuffled_95th"], Interval(**saved["gap"]), saved["other_links_nmi"]
    )
