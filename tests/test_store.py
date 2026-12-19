"""These run against a real MySQL server: `docker compose up -d --wait mysql`, or CI's service."""

import os
from contextlib import closing

import numpy as np
import pandas as pd
import pymysql
import pytest

from lesionlab.config import CLASSES, MEL
from lesionlab.evaluate.analysis import FoldRule, Scored
from lesionlab.store import db

TEST_DB = "lesionlab_test"


@pytest.fixture(scope="module")
def server():
    """An empty test database, never the real one."""
    try:
        admin = db.connect(owner=True, database="mysql")
    except (KeyError, pymysql.err.OperationalError) as e:
        if os.environ.get("CI"):
            raise  # in CI a missing server is a failure, not a reason to skip
        pytest.skip(f"no MySQL server: {e}")
    with closing(admin), admin.cursor() as cur:
        cur.execute(f"DROP DATABASE IF EXISTS {TEST_DB}")
        cur.execute(f"CREATE DATABASE {TEST_DB}")
        with closing(db.connect(owner=True, database=TEST_DB)) as owner:
            db.create_tables(owner)
            db.create_tables(owner)  # running it twice must be harmless
            db.add_lesions(owner, meta(), "test")
        yield
        cur.execute(f"DROP DATABASE {TEST_DB}")
        cur.execute(f"DROP DATABASE {TEST_DB}_mlflow")


@pytest.fixture
def conn(server):
    with closing(db.connect(database=TEST_DB)) as c:
        yield c


def meta() -> pd.DataFrame:
    """Four lesions, one of them with two photos."""
    return pd.DataFrame(
        {
            "image_id": ["I0", "I1", "I2", "I3", "I4"],
            "lesion_id": ["L0", "L0", "L1", "L2", "L3"],
            "ham_lesion_id": ["H0", "H9", "H1", "H2", "H3"],
            "label": [MEL, MEL, MEL, 5, 5],
            "dataset": "rosendahl",
            "dx_type": "histo",
            "sex": ["female", "female", "male", "unknown", "male"],
            "age": [40.0, 40.0, 55.0, np.nan, 70.0],
            "fold": [0, 0, 1, 0, 1],
        }
    )


def scored(risks, arm="arm") -> Scored:
    prob = np.zeros((4, len(CLASSES)))
    prob[:, MEL] = risks
    lesions = pd.DataFrame({"lesion_id": ["L0", "L1", "L2", "L3"]})
    return Scored(arm, lesions, prob, prob, np.zeros(4, int))


def rules(*cutoffs) -> list[FoldRule]:
    return [FoldRule(np.ones(len(CLASSES)), 1.0, c) for c in cutoffs]


def test_counts_use_each_folds_own_cutoff(conn):
    # Fold 0 cutoff 0.5: L0 found, L2 cleared. Fold 1 cutoff 0.2: L1 missed, L3 false alarm.
    assert db.add_model(conn, scored([0.6, 0.1, 0.4, 0.3]), rules(0.5, 0.2), "v1", "test")
    counts = db.melanoma_counts(conn, "v1").loc["arm"]
    assert counts.to_dict() == {"found": 1, "missed": 1, "cleared": 1, "false_alarms": 1}


def test_loading_twice_changes_nothing(conn):
    assert db.add_lesions(conn, meta(), "test") == 0
    first = db.add_model(conn, scored([0.1] * 4, "twice"), rules(0.5, 0.5), "v1", "test")
    assert first is not None
    again = db.add_model(conn, scored([0.9] * 4, "twice"), rules(0.5, 0.5), "v1", "test")
    assert again is None


def test_unknown_sex_and_age_are_stored_as_missing(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT sex, age FROM lesions WHERE lesion_id = 'L2'")
        assert cur.fetchone() == (None, None)


def test_a_failed_load_leaves_nothing_behind(conn):
    bad = scored([0.1, 0.2, 0.3, 1.7], "broken")  # a risk above 1 breaks a table rule
    with pytest.raises(pymysql.err.OperationalError, match="risk_is_probability"):
        db.add_model(conn, bad, rules(0.5, 0.5), "v1", "test")
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM models WHERE arm = 'broken'")
        assert cur.fetchone() == (0,)
        cur.execute("SELECT COUNT(*) FROM audit_log WHERE subject = 'broken'")
        assert cur.fetchone() == (0,)


def test_a_photo_cannot_belong_to_an_unknown_lesion(conn):
    with pytest.raises(pymysql.err.IntegrityError), db.transaction(conn) as cur:
        cur.execute("INSERT INTO images VALUES ('I9', 'nobody', 'H9')")


@pytest.mark.parametrize("sql", ["UPDATE audit_log SET actor = 'x'", "DELETE FROM audit_log"])
def test_audit_log_cannot_be_rewritten_even_by_the_owner(server, sql):
    with closing(db.connect(owner=True, database=TEST_DB)) as owner:
        refused = pytest.raises(pymysql.err.OperationalError, match="audit log cannot be")
        with refused, db.transaction(owner) as cur:
            cur.execute(sql)
        with owner.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM audit_log WHERE actor = 'test'")
            assert cur.fetchone()[0] > 0


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE predictions SET p_melanoma = 0",
        "DELETE FROM lesions",
        "TRUNCATE audit_log",
        "DROP TABLE audit_log",
    ],
)
def test_app_account_can_only_read_and_add(conn, sql):
    refused = pytest.raises(pymysql.err.OperationalError, match="command denied")
    with refused, conn.cursor() as cur:
        cur.execute(sql)


def test_passwords_are_written_once_and_never_changed(tmp_path):
    env = tmp_path / ".env"
    env.write_text("OTHER=keep me", encoding="utf-8")
    assert db.write_env(env) == list(db.PASSWORDS)
    before = env.read_text(encoding="utf-8")
    assert before.startswith("OTHER=keep me\n")
    assert db.write_env(env) == []
    assert env.read_text(encoding="utf-8") == before
