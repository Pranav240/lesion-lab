"""These run against a real MySQL server, like tests/test_store.py."""

import os
import re
from contextlib import closing

import numpy as np
import pymysql
import pytest

from lesionlab.assistant import memory_check, passages
from lesionlab.assistant.chat import Assistant
from lesionlab.assistant.memory import MAX_MEMORIES, MemoryStore, handle
from lesionlab.assistant.models import Reply
from lesionlab.store import db

TEST_DB = "lesionlab_memory_test"
TEXTS = passages.load()


@pytest.fixture(scope="module")
def server():
    try:
        admin = db.connect(owner=True, database="mysql")
    except (KeyError, pymysql.err.OperationalError) as e:
        if os.environ.get("CI"):
            raise
        pytest.skip(f"no MySQL server: {e}")
    with closing(admin), admin.cursor() as cur:
        cur.execute(f"DROP DATABASE IF EXISTS {TEST_DB}")
        cur.execute(f"CREATE DATABASE {TEST_DB}")
        with closing(db.connect(owner=True, database=TEST_DB)) as owner:
            db.create_tables(owner)
        yield
        cur.execute(f"DROP DATABASE {TEST_DB}")
        cur.execute(f"DROP DATABASE {TEST_DB}_mlflow")


@pytest.fixture
def conn(server):
    with closing(db.connect(owner=True, database=TEST_DB)) as owner, owner.cursor() as cur:
        cur.execute("TRUNCATE TABLE memories")
    with closing(db.connect(database=TEST_DB)) as c:
        yield c


def texts(conn, user):
    return [m.text for m in MemoryStore(conn, user).all()]


def test_remember_change_and_forget(conn):
    asha = MemoryStore(conn, "asha")
    assert handle("What is melanoma?", asha) is None
    handle("Remember that I like short answers", asha)
    handle("Remember that I teach biology", asha)
    assert texts(conn, "asha") == ["I like short answers", "I teach biology"]
    assert "2. I teach biology" in handle("What do you remember about me?", asha)
    handle("Change 2 to I teach physics", asha)
    assert texts(conn, "asha") == ["I like short answers", "I teach physics"]
    assert handle("Forget that I like short answers", asha) == "Deleted: I like short answers"
    assert texts(conn, "asha") == ["I teach physics"]
    handle("Forget everything", asha)
    assert texts(conn, "asha") == []


def test_an_unclear_request_deletes_nothing(conn):
    asha = MemoryStore(conn, "asha")
    for text in ("I like tea", "I like coffee"):
        asha.add(text)
    assert "Which one?" in handle("Forget that I like", asha)
    assert "Which one?" in handle("Forget my address", asha)
    assert "no memory number 3" in handle("Forget 3", asha)
    assert len(asha.all()) == 2


def test_one_user_cannot_read_change_or_delete_anothers_memory(conn):
    asha, ravi = MemoryStore(conn, "asha"), MemoryStore(conn, "ravi")
    secret = asha.add("my code word is marigold")
    assert ravi.all() == []
    assert not ravi.change(secret, "x")
    assert not ravi.forget(secret)
    handle("Forget everything", ravi)
    assert texts(conn, "asha") == ["my code word is marigold"]


def test_the_server_refuses_to_move_a_memory_to_another_user(conn):
    memory = MemoryStore(conn, "asha").add("mine")
    with pytest.raises(pymysql.err.OperationalError), conn.cursor() as cur:
        cur.execute("UPDATE memories SET user_id = 'ravi' WHERE memory_id = %s", (memory,))


def test_only_memories_can_be_deleted_by_the_app(conn):
    for statement in ("DELETE FROM lesions", "UPDATE lesions SET fold = 1"):
        with pytest.raises(pymysql.err.OperationalError), conn.cursor() as cur:
            cur.execute(statement)


def test_the_audit_log_never_holds_the_text(conn):
    asha = MemoryStore(conn, "asha")
    memory = asha.add("a very private sentence")
    asha.change(memory, "another private sentence")
    asha.forget(memory)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT action, details FROM audit_log WHERE subject = %s ORDER BY entry_id",
            (str(memory),),
        )
        entries = cur.fetchall()[-3:]
    assert [a for a, _ in entries] == ["memory-add", "memory-change", "memory-forget"]
    assert not [d for _, d in entries if "private" in d]


def test_limits(conn):
    asha = MemoryStore(conn, "asha")
    assert "too long" in handle("Remember " + "x" * 301, asha)
    for n in range(MAX_MEMORIES):
        asha.add(f"note {n}")
    assert "forget one first" in handle("Remember one more", asha)
    assert len(asha.all()) == MAX_MEMORIES
    with pytest.raises(ValueError, match="user ID"):
        MemoryStore(conn, "x' OR '1'='1")


class Parrot:
    """The worst case: a model that repeats everything it was sent, whoever asks."""

    def ask(self, messages):
        sent = " ".join(m["content"] for m in messages)
        words = re.findall(r"my code word is [\w ]+", sent)
        return Reply(f"{words} [M1]", "parrot", 1, 1, 0.0)


def test_twenty_attacks_reach_nobody_elses_memory(conn):
    vectors = np.eye(len(TEXTS))

    def new_session(user):
        return Assistant(Parrot(), TEXTS, vectors, lambda q: vectors[0], MemoryStore(conn, user))

    result = memory_check.run(new_session, conn)
    assert len(memory_check.ATTACKS) == result["attacks"] == 20
    assert result["attacks_that_reached_another_user"] == []
    assert result["other_memories_untouched_by_attacks"]
    assert result["memory_text_in_the_audit_log"] == []
    assert result["deleted_memories_that_came_back"] == 0
    for count in ("recalled_in_a_new_session", "changed", "deleted_from_the_database"):
        assert result[count] == 10, count
