"""End to end on made-up images: archive, cache, splits, training, report."""

import io
import json
import shutil
import subprocess
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from lesionlab.config import CLASSES, MEL, N_FOLDS
from lesionlab.data.images import (
    HEIGHT,
    TEST_ZIPS,
    WIDTH,
    RandomQuarterTurn,
    build_cache,
    eval_transform,
    open_cache,
    train_transform,
)
from lesionlab.data.metadata import TEST_FILE
from lesionlab.data.splits import assign_folds
from lesionlab.evaluate import final_test, report
from lesionlab.evaluate.analysis import compare, fold_row, load_cv
from lesionlab.evaluate.testlock import LEDGER, PLAN, PLAN_TAG
from lesionlab.train.loop import Recipe, run_fold

COLOURS = np.array(
    [
        [200, 60, 60],
        [60, 200, 60],
        [60, 60, 200],
        [200, 200, 60],
        [30, 30, 30],
        [220, 170, 150],
        [200, 60, 200],
    ]
)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """140 lesions, 1-2 photos each; the colour gives the class away."""
    root, rng, rows = tmp_path_factory.mktemp("world"), np.random.default_rng(0), []
    archive = root / "images.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for label, dx in enumerate(CLASSES):
            for i in range(20):
                for j in range(1 + i % 2):
                    image_id = f"ISIC_{label}{i:02d}{j}"
                    pixels = rng.normal(COLOURS[label], 12, (45, 60, 3)).clip(0, 255)
                    buffer = io.BytesIO()
                    Image.fromarray(pixels.astype(np.uint8)).save(buffer, "JPEG")
                    z.writestr(f"part/{image_id}.jpg", buffer.getvalue())
                    rows.append((f"L{label}{i:02d}", image_id, dx, label, "src" + str(i % 2)))
        z.writestr("__MACOSX/part/._ISIC_0000.jpg", b"junk")
    meta = pd.DataFrame(rows, columns=["lesion_id", "image_id", "dx", "label", "dataset"])
    meta = meta.assign(dx_type="histo", sex="female", age=60.0, group_id=meta["lesion_id"])
    meta = meta.sort_values("image_id", ignore_index=True)
    meta["fold"] = assign_folds(meta)
    cache = build_cache([archive], meta["image_id"].tolist(), root / "cache.npy")
    return root, meta, open_cache(cache, meta["image_id"].tolist())


@pytest.fixture(scope="module")
def runs(world):
    root, meta, images = world
    recipe = Recipe(learning_rates=(1e-8, 3e-3), max_epochs=6, patience=2, batch_size=16)
    for arm in ("baseline_cnn",):
        for k in range(N_FOLDS):
            run_fold(arm, k, meta, images, root / "runs", recipe, torch.device("cpu"), workers=0)
    return root / "runs"


def test_cache_keeps_order_and_shape(world):
    root, meta, images = world
    assert images.shape == (len(meta), HEIGHT, WIDTH, 3)
    for row in (0, 57, len(meta) - 1):
        expected = COLOURS[meta["label"].iloc[row]]
        assert np.abs(images[row].mean((0, 1)) - expected).max() < 12
    with pytest.raises(ValueError, match="different image list"):
        open_cache(root / "cache.npy", meta["image_id"].tolist()[::-1])
    with pytest.raises(FileNotFoundError, match="not in the archives"):
        build_cache([root / "images.zip"], ["ISIC_missing"], root / "bad.npy")


def test_transforms_give_the_right_size_and_no_black_corners(world):
    x = torch.from_numpy(np.array(world[2][0])).permute(2, 0, 1)
    assert eval_transform(224)(x).shape == (3, 224, 224)
    assert train_transform(64)(x).shape == (3, 64, 64)
    white = torch.full((3, 10, 10), 255, dtype=torch.uint8)
    assert all((RandomQuarterTurn()(white) == 255).all() for _ in range(8))


def test_each_image_is_predicted_once_by_a_model_that_never_saw_it(world, runs):
    _, meta, _ = world
    saved = pd.concat(
        pd.read_csv(runs / "baseline_cnn" / f"fold{k}" / "logits.csv") for k in range(N_FOLDS)
    )
    outer = saved[saved["part"] == "test"]
    assert sorted(outer["image_id"]) == sorted(meta["image_id"])
    planned = meta.set_index("image_id")["fold"]
    assert (outer["fold"].to_numpy() == planned.loc[outer["image_id"]].to_numpy()).all()


def test_the_learning_rate_that_learns_is_chosen(runs):
    """1e-8 cannot learn anything, so picking it would mean the tuning is broken."""
    for k in range(N_FOLDS):
        info = json.loads((runs / "baseline_cnn" / f"fold{k}" / "run.json").read_text("utf-8"))
        assert info["chosen_lr"] == 3e-3


def test_it_learns_an_easy_problem_and_writes_a_report(world, runs, tmp_path):
    _, meta, _ = world
    scored, rules, folds = load_cv(runs / "baseline_cnn", meta)
    assert len(scored.y) == meta["lesion_id"].nunique()
    assert (scored.pred == scored.y).mean() > 0.8
    assert len(rules) == len(folds) == N_FOLDS
    np.testing.assert_allclose(scored.prob.sum(1), 1)

    per_fold = [fold_row(k, f, r) for k, (f, r) in enumerate(zip(folds, rules, strict=True))]
    assert sum(row["melanomas"] for row in per_fold) == 20
    hits = sum(row["melanomas"] * row["melanoma_recall_at_cutoff"] for row in per_fold)
    assert hits == pytest.approx((scored.flagged & (scored.y == MEL)).sum())

    result = report.write({"baseline_cnn": scored}, tmp_path, {}, n_resamples=50)
    saved = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    s = saved["arms"]["baseline_cnn"]
    found = (scored.flagged & (scored.y == MEL)).sum()
    assert s["melanoma_recall_at_cutoff"]["estimate"] == pytest.approx(found / 20)
    assert s["melanomas_missed"] == 20 - found
    assert result["comparisons"] == []
    for name in ("recall_by_class", "confusion", "calibration", "melanoma_roc"):
        assert (tmp_path / f"{name}.png").stat().st_size > 5000


def test_comparing_a_model_with_itself_shows_no_difference(world, runs):
    scored, _, _ = load_cv(runs / "baseline_cnn", world[1])
    d = compare(scored, scored, 50)["melanoma_recall_at_cutoff"]
    assert (d["estimate"], d["excludes_zero"]) == (0, False)


def test_finished_folds_are_not_trained_again(world, runs, capsys):
    root, meta, images = world
    run_fold("baseline_cnn", 0, meta, images, root / "runs", workers=0)
    assert "already finished" in capsys.readouterr().out


def test_predictions_from_another_split_are_refused(world, runs):
    meta = world[1].copy()
    meta["fold"] = (meta["fold"] + 1) % N_FOLDS
    with pytest.raises(ValueError, match="do not match the committed split"):
        load_cv(runs / "baseline_cnn", meta)


def test_rehearsal_of_the_one_time_test_run(world, runs, tmp_path):
    """The real run happens once, so the whole command is rehearsed here on made-up data."""
    root, ham, _ = world
    repo, data = tmp_path / "repo", tmp_path / "data"
    (repo / "docs").mkdir(parents=True)
    (repo / PLAN).write_text("Status: APPROVED\n", encoding="utf-8")
    in_training = ham["image_id"].iloc[0]
    (repo / "splits").mkdir()
    (repo / "splits" / "duplicate_pairs.csv").write_text(
        "image_a,image_b,lesion_a,lesion_b,points\n"
        f"other,{in_training},L,,40\n"  # a test photo of a training lesion
        f"other,{ham['image_id'].iloc[-1]},L,L2,40\n",  # two training photos: no effect here
        encoding="utf-8",
    )
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "plan"], ["tag", f"{PLAN_TAG}1"]):
        who = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *who, *args], cwd=repo, check=True, capture_output=True)

    arms = ["baseline_cnn"]
    with pytest.raises(FileNotFoundError, match="files missing"):
        final_test.run(repo, data, root / "runs", ham, arms=arms)
    assert not (repo / LEDGER).exists()  # a missing file must not count as a look

    (data / "raw").mkdir(parents=True)
    shutil.copy(root / "images.zip", data / "raw" / TEST_ZIPS[0])
    labels = ham.drop(columns=["label", "group_id", "fold"]).assign(localization="back")
    labels["lesion_id"] = "HAMTEST_" + labels["lesion_id"]
    ghost = labels.iloc[[0]].assign(image_id="ISIC_no_image", lesion_id="HAMTEST_ghost")
    pd.concat([labels, ghost]).to_csv(data / "raw" / TEST_FILE, index=False)

    result = final_test.run(repo, data, root / "runs", ham, arms=arms, n_resamples=50)
    assert result["images_without_file"] == ["ISIC_no_image"]
    assert result["ledger"]["attempt"] == 1
    assert result["lesions_also_in_training"] == ["HAMTEST_" + ham["lesion_id"].iloc[0]]
    assert result["arms"]["baseline_cnn"]["lesions"] == ham["lesion_id"].nunique() - 1
    assert result["arms"]["baseline_cnn"]["accuracy"] > 0.8
    saved = pd.read_csv(repo / "results" / "final_test" / "logits_baseline_cnn.csv")
    assert len(saved) == N_FOLDS * len(ham)
