"""The retraining rules, on made-up data. Nothing here looks at a real result."""

import json
import os
from contextlib import closing

import numpy as np
import pandas as pd
import pymysql
import pytest
import torch
from sklearn.metrics import log_loss as sk_log_loss

from lesionlab.config import CLASSES, MEL
from lesionlab.evaluate.bootstrap import Interval
from lesionlab.retrain import head as H
from lesionlab.retrain import run
from lesionlab.retrain import schedule as S
from lesionlab.retrain.features import extract, save
from lesionlab.retrain.registry import Registry, mysql_uri
from lesionlab.retrain.steps import Photos, Steps
from lesionlab.store import db

NV = CLASSES.index("nv")


def lesions(n=2000, share=0.2) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "lesion_id": [f"L{i:04d}" for i in range(n)],
            "label": np.where(rng.random(n) < share, "mel", "nv"),
            "fold": np.arange(n) % 5,
        }
    )


# --- the schedule


@pytest.fixture(scope="module")
def batches():
    return {b.batch_id: b.lesions for b in S.schedule(lesions(), n_start=300)}


def test_order_of_arrival(batches):
    assert list(batches) == [
        "start",
        "batch-1",
        "batch-2",
        "spoiled-repeats",
        "batch-3",
        "batch-4",
        "spoiled-labels",
        "batch-5",
        "batch-6",
    ]


def test_good_batches_hold_every_training_lesion_once(batches):
    good = pd.concat([b for name, b in batches.items() if not name.startswith("spoiled")])
    frame = lesions()
    expected = frame[frame["fold"].isin(S.TRAIN_FOLDS)]
    pd.testing.assert_frame_equal(
        good.sort_values("lesion_id", ignore_index=True),
        expected[["lesion_id", "label"]].reset_index(drop=True),
    )
    sizes = [len(b) for name, b in batches.items() if name.startswith("batch")]
    assert len(batches["start"]) == 300 and max(sizes) - min(sizes) <= 1


def test_repeats_batch_holds_50_lesions_from_the_start(batches):
    repeated, real = batches["spoiled-repeats"], batches["batch-3"]
    assert repeated["lesion_id"].isin(batches["start"]["lesion_id"]).sum() == 50
    assert len(repeated) == len(real)
    assert repeated["lesion_id"].is_unique


def test_shuffled_batch_differs_from_batch_5_only_in_labels(batches):
    spoiled, real = batches["spoiled-labels"], batches["batch-5"]
    assert (spoiled["lesion_id"] == real["lesion_id"]).all()
    assert spoiled["label"].value_counts().equals(real["label"].value_counts())
    changed = (spoiled["label"] != real["label"]).mean()
    assert 0.1 < changed < S.SHUFFLED  # many swaps put the same label back


def test_schedule_is_the_same_every_time(batches):
    again = S.schedule(lesions().sample(frac=1, random_state=3), n_start=300)
    assert all(b.lesions.equals(batches[b.batch_id]) for b in again)


# --- the checks

FOLD = pd.Series({**{f"T{i}": i % 3 for i in range(10)}, "G": 3, "F": 4})


def delivery(ids=None, labels=None) -> pd.DataFrame:
    ids = ids or [f"T{i}" for i in range(10)]
    return pd.DataFrame({"lesion_id": ids, "label": labels or ["mel", "mel"] + ["nv"] * 8})


def check(batch, stored=(), unreadable=(), share=0.2):
    return S.problems(batch, FOLD, set(stored), set(unreadable), share)


def test_a_good_batch_passes():
    assert check(delivery()) == []
    assert check(delivery(), share=None) == []


def swapped(position, name):
    ids = [f"T{i}" for i in range(10)]
    ids[position] = name
    return ids


@pytest.mark.parametrize(
    ("batch", "extra", "text"),
    [
        (delivery(swapped(9, "T0")), {}, "1 lesions appear twice"),
        (delivery(), {"stored": ["T3", "T4"]}, "2 lesions are already stored"),
        (delivery(swapped(9, "X")), {}, "1 lesions are unknown"),
        (delivery(swapped(9, "G")), {}, "1 lesions are kept for testing"),
        (delivery(swapped(9, "F")), {}, "1 lesions are kept for testing"),
        (delivery(labels=["mel", "mole"] + ["nv"] * 8), {}, "1 labels are not one of the seven"),
        (delivery(), {"unreadable": ["T5"]}, "1 lesions have a photo that cannot be read"),
        (delivery(labels=["mel"] * 7 + ["nv"] * 3), {}, "70.0% melanomas"),
        (delivery(labels=["nv"] * 10), {}, "0.0% melanomas"),
        (delivery().iloc[:0], {}, "the batch is empty"),
    ],
)
def test_each_problem_is_found(batch, extra, text):
    found = check(batch, **extra)
    assert len(found) == 1 and text in found[0]


def test_share_may_be_exactly_three_times_the_start():
    assert check(delivery(labels=["mel"] * 6 + ["nv"] * 4)) == []


# --- the small model


def blobs(n=300, seed=0, gap=2.0):
    """Lesions with one to three photos each. Only the first feature carries the answer."""
    rng = np.random.default_rng(seed)
    melanoma = rng.random(n) < 0.25
    owner = np.repeat(np.arange(n), rng.integers(1, 4, n))
    x = rng.normal(size=(len(owner), 4))
    x[:, 0] += gap * melanoma[owner]
    return x, owner, melanoma


def test_risk_is_averaged_over_a_lesions_photos():
    risk = H.lesion_risk(np.array([0.2, 0.4, 0.9]), np.array([0, 0, 1]), 3)
    np.testing.assert_allclose(risk[:2], [0.3, 0.9])
    assert np.isnan(risk[2])


def test_log_loss_matches_scikit_learn():
    risk, y = np.array([0.1, 0.8, 0.3]), np.array([False, True, True])
    assert H.log_loss(risk, y).mean() == pytest.approx(sk_log_loss(y, risk))


def test_model_learns_and_survives_json():
    x, owner, melanoma = blobs()
    model = H.train(x, owner, melanoma)
    risk = H.lesion_risk(model.photo_risk(x), owner, len(melanoma))
    assert risk[melanoma].mean() > risk[~melanoma].mean() + 0.2
    copy = H.Head(**json.loads(json.dumps(model.as_dict())))
    np.testing.assert_array_equal(copy.photo_risk(x), model.photo_risk(x))
    assert model.lesions == len(melanoma) and model.strength in H.STRENGTHS


def test_a_lesion_counts_once_however_many_photos_it_has():
    x, owner, melanoma = blobs()
    again = np.concatenate([np.arange(len(x)), np.flatnonzero(owner < 50)])
    once = H._fit(x, owner, melanoma, 0.01)
    twice = H._fit(x[again], owner[again], melanoma, 0.01)
    np.testing.assert_allclose(once.photo_risk(x), twice.photo_risk(x), atol=1e-4)


# --- the rule


def comparison(low, high, old=0.60, new=0.60) -> H.Comparison:
    return H.Comparison(0.3, 0.3, Interval((low + high) / 2, low, high), old, new)


@pytest.mark.parametrize(
    ("result", "decision"),
    [
        (comparison(-0.02, -0.01), "promoted"),
        (comparison(-0.02, -0.01, new=0.58), "promoted"),  # a fall of exactly 2 points is allowed
        (comparison(-0.02, -0.01, new=0.579), "kept"),
        (comparison(-0.02, 0.0), "kept"),  # touching zero is not below zero
        (comparison(-0.02, 0.01), "kept"),
        (comparison(0.0, 0.02), "kept"),
        (comparison(0.01, 0.02), "set_aside"),
        (comparison(0.01, 0.02, new=0.70), "set_aside"),  # finding more does not excuse worse risks
    ],
)
def test_the_rule_in_the_plan(result, decision):
    assert H.decide(result)[0] == decision


def test_compare_has_the_right_sign():
    rng = np.random.default_rng(1)
    melanoma = rng.random(400) < 0.2
    good = np.clip(0.2 + 0.5 * melanoma + rng.normal(0, 0.05, 400), 0.01, 0.99)
    bad = np.full(400, 0.2) + rng.normal(0, 0.01, 400)
    assert H.decide(H.compare(bad, good, melanoma, 300))[0] == "promoted"
    assert H.decide(H.compare(good, bad, melanoma, 300))[0] == "set_aside"
    assert H.decide(H.compare(good, good, melanoma, 300))[0] == "kept"


# --- photo features


def test_features_keep_the_order_of_the_photos(tmp_path):
    class Brightness(torch.nn.Module):
        def forward(self, x):
            return x.mean((1, 2, 3))[:, None].expand(-1, 512)

    images = np.stack([np.full((256, 256, 3), v, np.uint8) for v in (200, 10, 120, 60, 90)])
    out = extract(Brightness(), images, batch=2)
    assert out.shape == (5, 512)
    assert out[:, 0].argsort().tolist() == [1, 3, 4, 2, 0]
    path = save(tmp_path / "f.npy", out)
    np.testing.assert_array_equal(np.load(path), out)
    assert [p.name for p in tmp_path.iterdir()] == ["f.npy"]


# --- the steps, against real MySQL and MLflow

RT_DB = "lesionlab_rt"


@pytest.fixture(scope="module")
def admin():
    try:
        conn = db.connect(owner=True, database="mysql")
    except (KeyError, pymysql.err.OperationalError) as e:
        if os.environ.get("CI"):
            raise
        pytest.skip(f"no MySQL server: {e}")
    with closing(conn), conn.cursor() as cur:
        cur.execute(f"DROP DATABASE IF EXISTS {RT_DB}_mlflow")
        yield cur
        cur.execute(f"DROP DATABASE IF EXISTS {RT_DB}")
        cur.execute(f"DROP DATABASE IF EXISTS {RT_DB}_mlflow")


N = 1000


def world() -> tuple[pd.DataFrame, Photos]:
    """1,000 lesions with two photos each, and features that separate melanoma quite well."""
    rng = np.random.default_rng(5)
    label = np.where(rng.random(N) < 0.25, MEL, NV)
    ids = np.array([f"L{i:04d}" for i in range(N)])
    meta = pd.DataFrame(
        {
            "image_id": [f"I{i}" for i in range(2 * N)],
            "lesion_id": np.repeat(ids, 2),
            "ham_lesion_id": np.repeat(ids, 2),
            "label": np.repeat(label, 2),
            "dataset": "made-up",
            "dx_type": "made-up",
            "sex": "unknown",
            "age": np.nan,
            "fold": np.repeat(np.arange(N) % 5, 2),
        }
    )
    x = rng.normal(size=(2 * N, 20))
    x[:, :5] += 0.6 * (meta["label"].to_numpy() == MEL)[:, None]
    pixels = rng.integers(0, 255, (2 * N, 4, 4, 3), np.uint8)
    return meta, Photos(meta["lesion_id"].to_numpy(), x, pixels)


@pytest.fixture
def steps(admin, tmp_path, request):
    meta, photos = world()
    admin.execute(f"DROP DATABASE IF EXISTS {RT_DB}")
    admin.execute(f"CREATE DATABASE {RT_DB}")
    with closing(db.connect(owner=True, database=RT_DB)) as owner:
        db.create_tables(owner)
        db.add_lesions(owner, meta, "test")
    files = tmp_path / "with a space"  # the real project folder has spaces too
    registry = Registry(mysql_uri(RT_DB), files, request.node.name)
    with closing(db.connect(database=RT_DB)) as conn:
        yield Steps(conn, registry, photos, n_resamples=300)


def plan(steps) -> list[S.Batch]:
    rows = steps._rows("SELECT lesion_id, label, fold FROM lesions")
    frame = pd.DataFrame(rows, columns=["lesion_id", "label", "fold"])
    return S.schedule(frame, n_start=120)


def state(steps) -> list:
    """Everything that a step could change."""
    tables = ("batches", "batch_lesions", "batch_decisions", "training_lesions", "audit_log")
    counts = [steps._rows(f"SELECT COUNT(*) FROM {t}")[0][0] for t in tables]
    return [*counts, steps.registry.champion()]


def test_the_whole_schedule(steps):
    made = {b.batch_id: steps.process(b, i) for i, b in enumerate(plan(steps))}
    assert made["start"] == "first"
    assert made["spoiled-repeats"] == "refused"
    assert "50 lesions are already stored" in steps.history()["reason"][3]
    assert set(made.values()) <= {"first", "refused", "promoted", "kept", "set_aside"}

    # Only good lesions were kept, and each step of each batch was logged once.
    have = steps._training()
    used = {name for name, d in made.items() if d not in ("refused", "set_aside")}
    assert set(have["batch_id"]) == used
    log = steps._rows("SELECT action, subject, COUNT(*) FROM audit_log GROUP BY action, subject")
    assert all(n == 1 for _, _, n in log)
    history = steps.history().set_index("batch")
    winners = history[history["decision"].isin(["first", "promoted"])]
    assert steps.registry.champion() == winners["new_version"].iloc[-1]


def test_the_command_reads_photos_in_the_right_order(steps, tmp_path, monkeypatch):
    """The saved files are in photo order, which need not be the order in the database."""
    meta, photos = world()
    order = np.random.default_rng(2).permutation(len(meta))
    (tmp_path / "cache").mkdir()
    for name, values in (("ham_256", photos.pixels), ("features_imagenet", photos.features)):
        np.save(tmp_path / "cache" / f"{name}.npy", values[order])
    ids = meta["image_id"].iloc[order]
    ids.to_csv(tmp_path / "cache" / "ham_256.ids.csv", index=False)
    monkeypatch.setattr("lesionlab.retrain.run.Registry", lambda *a: steps.registry)
    with run.open_steps(tmp_path, RT_DB) as opened:
        lesion, owner = opened.photos.of(["L0007", "L0003"])
        mine, _ = photos.of(["L0007", "L0003"])
        assert sorted(owner) == [0, 0, 1, 1]
        np.testing.assert_allclose(np.sort(lesion, axis=0), np.sort(mine, axis=0))
        assert (opened.photos.lesion == meta["lesion_id"].to_numpy()[order]).all()
        history = run.run_all(opened, n_start=120)
        assert history["decision"].notna().all() and len(history) == 9
        with pytest.raises(KeyError):
            run.run_step(opened, "receive", "no-such-batch")


def test_running_a_step_twice_changes_nothing(steps):
    for i, batch in enumerate(plan(steps)[:2]):
        for step in (
            lambda b=batch, p=i: steps.receive(b, p),
            lambda b=batch: steps.check(b.batch_id),
            lambda b=batch: steps.train(b.batch_id),
            lambda b=batch: steps.decide(b.batch_id),
        ):
            first = step(), state(steps)
            assert (step(), state(steps)) == first


def test_training_that_dies_half_way_is_finished_by_a_retry(steps, monkeypatch):
    batch = plan(steps)[0]
    steps.receive(batch, 0)
    client = steps.registry.client
    with monkeypatch.context() as m:
        m.setattr(client, "create_model_version", lambda *a, **k: (_ for _ in ()).throw(OSError))
        with pytest.raises(OSError):
            steps.train(batch.batch_id)
    assert steps.registry.version_for(batch.batch_id) is None
    assert steps.train(batch.batch_id) == 1
    runs = client.search_runs([steps.registry.experiment])
    assert sorted(r.info.status for r in runs) == ["FINISHED", "KILLED"]
    assert steps.decide(batch.batch_id) == "first"
    assert len(steps._training()) == len(batch.lesions)


def test_a_promotion_that_dies_before_the_label_moves_is_finished(steps, monkeypatch):
    batch = plan(steps)[0]
    steps.receive(batch, 0)
    steps.train(batch.batch_id)
    with monkeypatch.context() as m:
        m.setattr(steps.registry, "set_champion", lambda v: (_ for _ in ()).throw(OSError))
        with pytest.raises(OSError):
            steps.decide(batch.batch_id)
    assert steps.registry.champion() is None
    assert steps.decide(batch.batch_id) == "first"
    assert steps.registry.champion() == 1


def test_a_person_can_overrule_and_a_retry_does_not_undo_it(steps, monkeypatch):
    first, second = plan(steps)[:2]
    steps.process(first, 0)
    monkeypatch.setattr("lesionlab.retrain.steps.decide", lambda c: ("promoted", "for the test"))
    assert steps.process(second, 1) == "promoted"
    assert steps.registry.champion() == 2
    steps.set_champion(1, "a person", "looked wrong")
    steps.decide(second.batch_id)
    assert steps.registry.champion() == 1
    entry = steps._rows("SELECT actor, details FROM audit_log WHERE action = 'champion-by-hand'")
    assert entry[0][0] == "a person" and json.loads(entry[0][1])["before"] == 2


def test_batches_go_one_at_a_time_and_refused_ones_are_never_trained_on(steps):
    batches = plan(steps)
    steps.receive(batches[0], 0)
    with pytest.raises(RuntimeError, match="no decision yet"):
        steps.receive(batches[1], 1)
    steps.train(batches[0].batch_id)
    steps.decide(batches[0].batch_id)
    bad = S.Batch("again", batches[0].lesions)
    assert steps.process(bad, 1) == "refused"
    with pytest.raises(RuntimeError, match="refused"):
        steps.train("again")
    with pytest.raises(LookupError):
        steps.check("never-sent")


@pytest.mark.parametrize("fold", [3, 4])
def test_the_server_itself_keeps_gate_and_final_lesions_out(steps, fold):
    steps.receive(plan(steps)[0], 0)
    name = steps._rows("SELECT lesion_id FROM lesions WHERE fold = %s LIMIT 1", fold)[0][0]
    insert = "INSERT INTO training_lesions VALUES (%s, %s, 'nv', 'start')"
    with pytest.raises(pymysql.err.OperationalError), db.transaction(steps.conn) as cur:
        cur.execute(insert, (name, fold))
    # Claiming a different fold does not help: the pair must exist in the lesions table.
    with pytest.raises(pymysql.err.IntegrityError), db.transaction(steps.conn) as cur:
        cur.execute(insert, (name, 0))


def test_a_flat_photo_counts_as_unreadable(steps):
    steps.photos.pixels[0] = 0
    assert steps.photos.unreadable(["L0000", "L0001", "nobody"]) == {"L0000", "nobody"}
